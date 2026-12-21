"""Sample an open-weight Hugging Face chat model on Modal."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext

import modal

from .backend import Completion, SamplingConfig
from .decoding import make_response_decoder
from .rendering import Message

app = modal.App("math-rl-evaluation")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", "transformers==5.27.1", "jinja2>=3.1,<4", "math-verify==0.9.0", "httpx>=0.27,<1")
    .add_local_python_source("tinker_workflows")
)


@app.cls(image=image, gpu="L40S", max_containers=1, timeout=1800)
class ChatWorker:
    model_id: str = modal.parameter()

    @modal.enter()
    def load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.bfloat16).to("cuda").eval()

    @modal.method()
    def sample(
        self, messages: list[Message], config: SamplingConfig, response_start: str, response_end: str,
    ) -> Completion:
        import torch
        from transformers import GenerationConfig

        template_options = {} if config.thinking == "default" else {"enable_thinking": config.thinking == "on"}
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_options,
        )
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
        stops = self.model.generation_config.eos_token_id
        temperature = config.temperature if config.temperature is not None else 1.0
        top_p = config.top_p if config.top_p is not None else 1.0
        top_k = config.top_k if config.top_k is not None else -1
        generation = GenerationConfig(
            max_new_tokens=config.max_tokens,
            do_sample=temperature > 0,
            num_beams=1,
            eos_token_id=stops,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
        )
        if generation.do_sample:
            generation.temperature = temperature
            generation.top_p = top_p
            generation.top_k = max(0, top_k)
        devices = [device] if device.type == "cuda" else []
        rng = torch.random.fork_rng(devices=devices) if config.seed is not None else nullcontext()
        with torch.inference_mode(), rng:
            if config.seed is not None:
                torch.manual_seed(config.seed)
            output = self.model.generate(**inputs, generation_config=generation)

        prompt_tokens = inputs["input_ids"].shape[1]
        tokens = output[0, prompt_tokens:].tolist()
        stop_ids = {stops} if isinstance(stops, int) else set(stops or ())
        visible = make_response_decoder(
            self.tokenizer, response_start=response_start, response_end=response_end,
        )(tokens)
        reasoning = ""
        if response_start:
            raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
            prefix, marker, _ = raw.rpartition(response_start)
            reasoning = prefix if marker else raw
        return Completion(
            visible=visible, reasoning=reasoning, reasoning_tokens=None,
            prompt_tokens=prompt_tokens, tokens=len(tokens),
            finish="stop" if tokens and tokens[-1] in stop_ids else "length",
        )


class ModalChatBackend:
    def __init__(self, worker: ChatWorker, response_start: str, response_end: str) -> None:
        self._worker = worker
        self._response_start = response_start
        self._response_end = response_end

    @classmethod
    @asynccontextmanager
    async def open(
        cls, model: str, *, response_start: str = "", response_end: str = "",
    ) -> AsyncIterator["ModalChatBackend"]:
        async with app.run.aio():
            yield cls(ChatWorker(model_id=model), response_start, response_end)

    async def sample(self, messages: list[Message], config: SamplingConfig) -> Completion:
        return await self._worker.sample.remote.aio(messages, config, self._response_start, self._response_end)
