"""Open a local browser playground backed by Tinker."""
import argparse
import json
import random
from functools import lru_cache

import gradio as gr
import tinker
from transformers import AutoTokenizer

from playground.chat import (
    add_chat_options,
    create_sampler,
    resolve_options,
    sample_reply,
    sampling_params,
    validate_few_shot,
)
from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.protocol import FEWSHOT


@lru_cache(maxsize=1)
def gsm8k_questions():
    return tuple(row["question"] for row in load_benchmark("gsm8k", split="test"))


def random_question(choice):
    if choice != "GSM8K question":
        return gr.skip(), None
    return random.choice(gsm8k_questions()), None


def build_app(model, checkpoint, configured_prefix, max_tokens):
    tokenizer = AutoTokenizer.from_pretrained(model)
    params = sampling_params(tokenizer, max_tokens)

    async def respond(text, history, prefix_mode, custom_json):
        text = text.strip()
        if not text:
            return gr.skip(), gr.skip(), ""
        try:
            if prefix_mode == "Custom JSON":
                prefix = validate_few_shot(json.loads(custom_json))
            else:
                prefix = {"Configured": configured_prefix, "Default": FEWSHOT, "Off": []}[prefix_mode]
        except ValueError as exc:
            return history, text, f"Invalid few-shot examples. {exc}"

        conversation = [{"role": item["role"], "content": item["content"]} for item in history]
        turn = {"role": "user", "content": text}
        with tinker.ServiceClient() as service:
            sampler = await create_sampler(service, model, checkpoint)
            answer, capped = await sample_reply(sampler, tokenizer, params, prefix + conversation + [turn])
        if not answer:
            return history, text, "No visible answer before the token cap." if capped else "No visible answer."
        status = f"Reached the {max_tokens:,}-token cap." if capped else ""
        return conversation + [turn, {"role": "assistant", "content": answer}], "", status

    with gr.Blocks(title="Tinker playground", analytics_enabled=False) as app:
        gr.Markdown(f"## Tinker playground\n{model}" + (" · saved checkpoint" if checkpoint else ""))
        conversation = gr.Chatbot(label="Conversation", height=420)
        with gr.Row():
            prompt = gr.Textbox(label="Message", scale=5)
            send = gr.Button("Send", variant="primary", scale=1)
        with gr.Row():
            picker = gr.Dropdown(["GSM8K question"], value=None, label="Try a random…")
            prefix_mode = gr.Dropdown(
                ["Configured", "Default", "Off", "Custom JSON"], value="Configured", label="Few-shot prompting",
            )
            clear = gr.Button("Clear conversation")
        custom_json = gr.Textbox(label="Few-shot messages (JSON)", lines=4, visible=False)
        status = gr.Markdown()

        picker.input(random_question, picker, [prompt, picker], api_name="random_question")
        prefix_mode.input(
            lambda choice: gr.Textbox(visible=choice == "Custom JSON"),
            prefix_mode, custom_json, queue=False, api_visibility="private",
        )
        inputs = [prompt, conversation, prefix_mode, custom_json]
        outputs = [conversation, prompt, status]
        send.click(respond, inputs, outputs, concurrency_id="chat", api_name="send")
        prompt.submit(respond, inputs, outputs, concurrency_id="chat", api_visibility="private")
        clear.click(
            lambda: ([], "", ""), outputs=outputs, concurrency_id="chat", api_visibility="private",
        )
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_chat_options(parser)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    model, checkpoint, few_shot = resolve_options(parser, args)
    build_app(model, checkpoint, few_shot, args.max_tokens).launch(
        server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=True,
    )


if __name__ == "__main__":
    main()
