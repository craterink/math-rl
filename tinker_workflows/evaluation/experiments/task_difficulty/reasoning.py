"""Token-level interruptions of structured reasoning messages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import takewhile
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class ReasoningInterruption:
    thinking_header: tuple[int, ...]
    thinking_stop_token: int
    answer_header: tuple[int, ...]
    answer_stop_token: int

    @classmethod
    def from_tokenizer(
        cls, tokenizer: PreTrainedTokenizerBase, answer_prefix: str, **chat_template_kwargs: object,
    ) -> ReasoningInterruption:
        """Derive the token framing from a chat template with structured reasoning."""
        example_thinking = "Example reasoning."
        messages = [{"role": "user", "content": "Example question."}]
        assistant = {"role": "assistant", "reasoning_content": example_thinking, "content": answer_prefix}
        prompt = cast(str, tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **chat_template_kwargs,
        ))
        continued = cast(str, tokenizer.apply_chat_template(
            [*messages, assistant], tokenize=False, add_generation_prompt=False,
            continue_final_message=True, **chat_template_kwargs,
        ))
        complete = cast(str, tokenizer.apply_chat_template(
            [*messages, assistant], tokenize=False, add_generation_prompt=False, **chat_template_kwargs,
        ))
        thinking_header, marker, answer_header = continued.removeprefix(prompt).partition(example_thinking)
        if not continued.startswith(prompt) or not marker or not complete.startswith(continued):
            raise ValueError("Chat template must preserve the prompt and structured reasoning in the assistant response")

        # Some tokenizers register the reasoning delimiter as an added token, not a special token.
        thinking_tokens = tokenizer.encode(thinking_header, add_special_tokens=False)
        answer_tokens = tokenizer.encode(answer_header, add_special_tokens=False)
        end_tokens = tokenizer.encode(complete[len(continued):], add_special_tokens=False)
        boundary_tokens = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        thinking_stop = next((token for token in answer_tokens if token in boundary_tokens), None)
        answer_stop = next((token for token in end_tokens if token in boundary_tokens), tokenizer.eos_token_id)
        if thinking_stop is None or not isinstance(answer_stop, int):
            raise ValueError("Chat template must expose a registered reasoning boundary and an answer stop token")
        return cls(tuple(thinking_tokens), thinking_stop, tuple(answer_tokens), answer_stop)

    def extract_thinking_tokens(self, tokens: Sequence[int]) -> list[int]:
        """Keep only the first reasoning segment, excluding its delimiters."""
        header_length = len(self.thinking_header)
        if tuple(tokens[:header_length]) != self.thinking_header:
            raise ValueError("Expected a reasoning message")
        return list(takewhile(lambda token: token != self.thinking_stop_token, tokens[header_length:]))

    def construct_answer_prompt(self, prompt: list[int], thinking: Sequence[int]) -> list[int]:
        """Close the supplied thinking prefix and begin a visible answer."""
        # If reasoning already ends in the template's separator, reuse those tokens.
        separator = self.answer_header[:self.answer_header.index(self.thinking_stop_token)]
        header = self.answer_header
        if separator and tuple(thinking[-len(separator):]) == separator:
            header = header[len(separator):]
        return [*prompt, *self.thinking_header, *thinking, *header]
