# Experiment configs

A config identifies the Tinker chat model, an optional sampler checkpoint, and the few-shot prompt to use. The checked-in [example](qwen35-4b.json) uses frozen Qwen3.5-4B. For a private run, copy it to a name ending in `.local.json`, which Git ignores.

- `model` is the Tinker model ID. For a checkpoint, it identifies the matching tokenizer.
- `sampler_checkpoint` is a saved `tinker://…/sampler_weights/…` URI, or `null` to use frozen model weights.
- `few_shot` optionally selects `default`, `off`, or a path relative to the config file. Custom prompt files contain a JSON array of alternating user and assistant messages.

The training CLI accepts `--experiment-config experiments/<name>.local.json` to write a config after saving a sampler checkpoint.
