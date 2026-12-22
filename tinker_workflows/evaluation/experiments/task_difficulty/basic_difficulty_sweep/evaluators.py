"""Construct the paired reasoning and instant-answer evaluators."""

from tml_renderers import renderers

from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.model_registry import MODEL_PROFILES, ThinkingEffort
from tinker_workflows.training.evaluation import PolicyEvaluator

def evaluators(model: str, prefix: str, *, effort: ThinkingEffort = "low",
               reasoning_thinking: bool = True, instant_thinking: bool = False):
    profile = MODEL_PROFILES[model]
    tokenizer = load_tokenizer(profile)
    # Preserve the date in the original sweep's GPT-OSS prompt.
    if isinstance(tokenizer.chat_template, str):
        tokenizer.chat_template = tokenizer.chat_template.replace(
            'strftime_now("%Y-%m-%d")', '"2026-12-21"'
        )

    renderer = getattr(renderers, profile.renderer_name)()
    _, parser = renderer.render_for_completion([])
    reasoning_options = profile.thinking_kwargs(thinking=reasoning_thinking, effort=effort)
    instant_options = profile.thinking_kwargs(thinking=instant_thinking, effort=effort)
    reasoning = PolicyEvaluator(
        MessageRenderer(BOXED), tokenizer, make_tml_response_decoder(parser),
        chat_template_kwargs=reasoning_options,
    )
    instant = PolicyEvaluator(
        MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
        lambda tokens: prefix + tokenizer.decode(tokens, skip_special_tokens=False),
        chat_template_kwargs=instant_options,
    )
    # Stop at either the tokenizer EOS or a generation stop defined by the renderer.
    native_stops = renderer.stop()
    if not isinstance(native_stops, list) or not all(isinstance(token, int) for token in native_stops):
        raise ValueError("Expected token-ID stops from the model renderer")
    stops = tuple(dict.fromkeys((*reasoning.stop_tokens, *native_stops)))
    return reasoning, instant, stops
