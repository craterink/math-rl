"""Pinned model profiles for paired reasoning and direct-answer evaluation."""

from dataclasses import dataclass

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from tinker_workflows.data.problem import Problem
from tinker_workflows.evaluation.decoding import make_response_decoder, make_tml_response_decoder
from tinker_workflows.tinker_models import INKLING_2_MINI_FREE, ModelConfiguration
from tinker_workflows.training.evaluation import PolicyEvaluator


@dataclass(frozen=True)
class ModelProfile:
    model: ModelConfiguration
    visible_start: str = "</think>"
    effort: str | None = "low"
    extra_stops: tuple[str, ...] = ()
    instant_stops: tuple[str, ...] = ()
    evaluator: type[PolicyEvaluator] = PolicyEvaluator

    def tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model.tokenizer_id, revision=self.model.tokenizer_revision)

    def decoder(self, tokenizer):
        return make_response_decoder(tokenizer, response_start=self.visible_start)

    def template_options(self, *, thinking: bool):
        options = {"reasoning_effort": self.effort} if self.effort else {}
        return {**options, "enable_thinking": thinking}


class InklingProfile(ModelProfile):
    def decoder(self, tokenizer):
        from tml_renderers.renderers import Inkling2

        _, parser = Inkling2().render_for_completion([])
        return make_tml_response_decoder(parser)

    def template_options(self, *, thinking: bool):
        return {"reasoning_effort": self.effort}


class GptOssProfile(ModelProfile):
    def tokenizer(self):
        tokenizer = super().tokenizer()
        # Freeze the template date so identical prompts remain replayable.
        tokenizer.chat_template = tokenizer.chat_template.replace(
            'strftime_now("%Y-%m-%d")', '"2026-12-21"'
        )
        return tokenizer


class Kimi2Profile(ModelProfile):
    def tokenizer(self):
        # Offline conversion needs tiktoken.model in a local directory.
        folder = snapshot_download(
            self.model.tokenizer_id, revision=self.model.tokenizer_revision,
            allow_patterns=["config.json", "tokenizer_config.json", "chat_template.jinja", "tiktoken.model"],
        )
        return AutoTokenizer.from_pretrained(folder)


class Kimi3Evaluator(PolicyEvaluator):
    """Encode XTML structural tokens separately from ordinary question text."""

    def prompt(self, problem: Problem, *, assistant_prefix: str = "") -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            self.renderer.render(problem), tokenize=True, add_generation_prompt=True,
            thinking=not assistant_prefix, thinking_effort=self.chat_template_kwargs["reasoning_effort"],
            return_dict=False,
        )
        if assistant_prefix:
            ids.extend(self.tokenizer.encode(assistant_prefix, add_special_tokens=False))
        return ids


class Kimi3Profile(ModelProfile):
    def tokenizer(self):
        # Only the pinned K3 tokenizer uses Moonshot's custom XTML encoder.
        return AutoTokenizer.from_pretrained(
            self.model.tokenizer_id, revision=self.model.tokenizer_revision, trust_remote_code=True,
        )


MODEL_PROFILES: dict[str, ModelProfile] = {
    "inkling": InklingProfile(
        INKLING_2_MINI_FREE, effort="minimal", instant_stops=("<|end_message|>",),
    ),
    "nemotron": ModelProfile(
        ModelConfiguration(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        ),
        effort=None,
    ),
    "gpt-oss": GptOssProfile(
        ModelConfiguration("openai/gpt-oss-120b", "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
        visible_start="<|channel|>final<|message|>",
    ),
    "glm": ModelProfile(
        ModelConfiguration("zai-org/GLM-5.3:peft:262144", "zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844"),
        extra_stops=("<|user|>", "<|observation|>"),
    ),
    "glm-flash": ModelProfile(
        ModelConfiguration("zai-org/GLM-5.3-Flash:peft:262144", "zai-org/GLM-5.3-Flash",
                           "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
        extra_stops=("<|user|>", "<|observation|>"),
    ),
    "kimi26": Kimi2Profile(
        ModelConfiguration("moonshotai/Kimi-K2.6:peft:131072", "moonshotai/Kimi-K2.6",
                           "7eb5002f6aadc958aed6a9177b7ed26bb94011bb"),
        effort=None, extra_stops=("<|im_end|>",),
    ),
    "kimi31": Kimi3Profile(
        ModelConfiguration("moonshotai/Kimi-K3.1-Pro:peft:262144", "moonshotai/Kimi-K3.1-Pro",
                           "c51ef0766d2cef8b78c972f97710245f9866c939"),
        evaluator=Kimi3Evaluator, visible_start="<|open|>response<|sep|>", extra_stops=("<|end_of_msg|>",),
    ),
}
