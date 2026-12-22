"""Load the pinned Hugging Face tokenizer associated with a model profile."""

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from tinker_workflows.model_registry import ModelProfile


def load_tokenizer(profile: ModelProfile) -> PreTrainedTokenizerBase:
    kwargs = dict(profile.tokenizer_kwargs)
    if "vocab_file" in kwargs:
        kwargs["vocab_file"] = hf_hub_download(
            profile.tokenizer_id, str(kwargs["vocab_file"]), revision=profile.tokenizer_revision,
        )
    return AutoTokenizer.from_pretrained(
        profile.tokenizer_id, revision=profile.tokenizer_revision, **kwargs,
    )
