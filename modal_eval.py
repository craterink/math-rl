"""Run the GSM8K evaluation on Modal with frozen or PEFT-adapted Qwen."""
import hashlib
import io
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
ADAPTERS = ROOT / "adapters"
app = modal.App("rl-dynamics-gsm8k")
cache = modal.Volume.from_name("rl-dynamics-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers==5.27.1", "peft", "math-verify==0.9.0", "jinja2", "tinker==0.43.0")
    .env({"HF_HOME": "/cache"})
    .add_local_python_source("evaluate")
)


@app.function(image=image, gpu="L40S", volumes={"/cache": cache}, timeout=1800)
def evaluate_rows(rows, adapter_mount, max_tokens, seed, activations, layer, prompt_sparsity):
    import numpy as np
    import torch
    from math_verify import parse, verify
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evaluate import FEWSHOT, MODEL, SUFFIX, last_box

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
    backbone = model.model
    if adapter_mount:
        merge_tinker_adapter(model, Path(adapter_mount))
    model.eval()
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    layer_index = None
    if activations:
        layer_index = layer if layer >= 0 else (3 * len(backbone.layers) + 3) // 4 - 1
        if layer_index >= len(backbone.layers):
            raise ValueError(f"Layer {layer_index} is outside the {len(backbone.layers)} decoder blocks.")
    with torch.inference_mode():
        for row in rows:
            messages = FEWSHOT + [{"role": "user", "content": row["question"] + SUFFIX}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            if prompt_sparsity:
                implicit = [
                    {"role": "system", "content": "You are a helpful math assistant. Provide the final answer in the end."},
                    {"role": "user", "content": row["question"] + " Please provide the final answer in the end."},
                ]
                paper_prompt = tokenizer.apply_chat_template(
                    implicit, tokenize=False, add_generation_prompt=True,
                )
                paper_inputs = tokenizer(
                    paper_prompt, add_special_tokens=False, return_tensors="pt",
                ).to("cuda")
                metrics, vectors = {}, {}
                for name, prompt_inputs in (("rollout_template", inputs), ("implicit_template", paper_inputs)):
                    states = backbone(**prompt_inputs, use_cache=False).last_hidden_state
                    vector = states[0, -1].float().cpu().numpy()
                    ids = prompt_inputs["input_ids"]
                    metrics[name] = dict(
                        activation_sparsity(vector),
                        prompt_tokens=ids.shape[1],
                        last_token_id=int(ids[0, -1]),
                    )
                    vectors[name] = vector
                stream = io.BytesIO()
                np.savez_compressed(stream, **vectors)
                yield dict(**row, prompt_sparsity=metrics), stream.getvalue()
                continue
            output = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=True, temperature=1.0,
                top_p=1.0, top_k=0, eos_token_id=stop, pad_token_id=stop,
            )
            generated = output[0, inputs["input_ids"].shape[1]:].tolist()
            if generated and generated[-1] == stop:
                generated.pop()
            decoded = tokenizer.decode(generated, skip_special_tokens=False)
            _, _, visible = decoded.partition("</think>")
            answer = last_box(visible)
            correct = bool(answer is not None and verify(
                parse("$" + row["gold_answer"] + "$"), parse("$" + answer + "$"),
            ))
            result = dict(**row, answer=answer, correct=correct, tokens=len(generated), response=decoded)
            archive = None
            if activations:
                prompt_length = inputs["input_ids"].shape[1]
                states = []

                def capture(_block, _args, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    states.append(hidden[0, prompt_length:].float())

                hook = backbone.layers[layer_index].register_forward_hook(capture)
                try:
                    backbone(input_ids=output[:, :prompt_length + len(generated)], use_cache=False)
                finally:
                    hook.remove()
                hidden, = states
                assert hidden.ndim == 2 and hidden.shape[0] == len(generated)
                result["activation_layer"] = layer_index
                result["activation_shape"] = list(hidden.shape)
                result["effective_dimension"] = effective_dimension(hidden)
                if len(generated) >= 256:
                    result["effective_dimension_first_256"] = effective_dimension(hidden[:256])
                stream = io.BytesIO()
                np.savez_compressed(
                    stream, hidden_states=hidden.cpu().numpy(),
                    token_ids=np.asarray(generated, dtype=np.int32), layer=layer_index,
                )
                archive = stream.getvalue()
            yield result, archive


def merge_tinker_adapter(model, directory):
    """Merge Tinker Qwen3.5 LoRA weights, including its split Q/K/V projections."""
    import torch
    from safetensors.torch import load_file

    config = json.loads((directory / "adapter_config.json").read_text())
    if (config["peft_type"] != "LORA" or config["bias"] != "none"
            or any(config.get(key) for key in (
                "use_dora", "use_rslora", "fan_in_fan_out", "alpha_pattern", "rank_pattern",
                "modules_to_save", "lora_bias",
            ))):
        raise ValueError("This runner expects a standard Tinker LoRA adapter with uniform scaling.")
    tensors = load_file(str(directory / "adapter_model.safetensors"))
    prefix, a_suffix, b_suffix = "base_model.model.", ".lora_A.weight", ".lora_B.weight"
    modules = [key[len(prefix):-len(a_suffix)] for key in tensors
               if key.startswith(prefix) and key.endswith(a_suffix)]
    if not modules or set(tensors) != {
        prefix + name + suffix for name in modules for suffix in (a_suffix, b_suffix)
    }:
        raise ValueError("Every exported tensor must belong to a matched LoRA A/B pair.")
    scale = config["lora_alpha"] / config["r"]
    with torch.no_grad():
        for name in modules:
            a, b = (tensors[prefix + name + suffix] for suffix in (a_suffix, b_suffix))
            if a.shape[0] != config["r"] or b.shape[1] != config["r"]:
                raise ValueError(f"Unexpected LoRA rank for {name}")
            parent, _, projection = name.rpartition(".")
            if parent.endswith(".linear_attn") and projection in ("in_proj_q", "in_proj_k", "in_proj_v"):
                block = model.get_submodule(parent)
                target = block.in_proj_qkv.weight
                start, width = {
                    "in_proj_q": (0, block.key_dim),
                    "in_proj_k": (block.key_dim, block.key_dim),
                    "in_proj_v": (2 * block.key_dim, block.value_dim),
                }[projection]
                target = target[start:start + width]
            elif name == "model.unembed_tokens":
                head = model.get_output_embeddings()
                if head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr():
                    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
                target = head.weight
            else:
                target = model.get_submodule(name).weight
            if target.shape != (b.shape[0], a.shape[1]):
                raise ValueError(f"LoRA shape does not match the base weight for {name}")
            delta = b.to(device=target.device, dtype=torch.float32) @ a.to(device=target.device, dtype=torch.float32)
            target.copy_(target.float().add_(delta, alpha=scale))
    print(f"Merged all {len(modules)} LoRA A/B pairs.", flush=True)


def activation_sparsity(vector):
    """Measure coordinate concentration in one final-token activation vector."""
    import numpy as np

    magnitudes = np.abs(np.asarray(vector, dtype=np.float64))
    energy = np.sort(magnitudes ** 2)[::-1]
    total = energy.sum()
    if not np.isfinite(total) or total <= 0 or len(energy) < 2:
        raise ValueError("Sparsity requires a finite, nonzero activation vector.")
    probabilities = energy / total
    positive = probabilities[probabilities > 0]
    width = len(energy)
    root_width = np.sqrt(width)
    return {
        "top5_energy": float(probabilities[:max(1, width // 20)].sum()),
        "top10_energy": float(probabilities[:max(1, width // 10)].sum()),
        "hoyer": float((root_width - magnitudes.sum() / np.sqrt(total)) / (root_width - 1)),
        "normalized_effective_rank": float(np.exp(-np.dot(positive, np.log(positive))) / width),
    }


def effective_dimension(hidden):
    """Count PCs needed to explain 90%, 95%, and 99% of completion variance."""
    import torch

    keys = ("0.90", "0.95", "0.99")
    if hidden.shape[0] < 2:
        return dict.fromkeys(keys)
    centered = hidden - hidden.mean(dim=0)
    smaller = centered if centered.shape[0] <= centered.shape[1] else centered.T
    eigenvalues = torch.linalg.eigvalsh(smaller @ smaller.T).clamp_min(0).flip(0)
    total = eigenvalues.sum()
    if total.item() == 0:
        return dict.fromkeys(keys)
    cumulative = eigenvalues.cumsum(0) / total
    return {key: int(torch.searchsorted(cumulative, float(key)).item()) + 1 for key in keys}


@app.local_entrypoint()
def main(
    clauses: int = 2, max_tokens: int = 1024, limit: int = 0, seed: int = 0,
    adapter: str = "", activations: bool = False, layer: int = -1, dataset: str = "",
    prompt_sparsity: bool = False,
):
    if prompt_sparsity and activations:
        raise ValueError("Choose prompt sparsity or completion activation capture per run.")
    if layer < -1 or (layer >= 0 and not activations):
        raise ValueError("Set --activations to select a zero-based decoder layer.")
    if max_tokens < 1 or limit < 0:
        raise ValueError("Use a positive token cap and a nonnegative limit.")
    dataset_path = ROOT / (dataset or f"clauses-{clauses}.jsonl")
    rows = list(map(json.loads, dataset_path.read_text().splitlines()))
    if limit:
        rows = rows[:limit]
    function = evaluate_rows
    adapter_mount = ""
    if adapter:
        if Path(adapter).name != adapter:
            raise ValueError("Use a directory name inside adapters/.")
        required = ("adapter_config.json", "adapter_model.safetensors")
        if not all((ADAPTERS / adapter / filename).is_file() for filename in required):
            raise ValueError("The adapter directory must contain a PEFT config and weights.")
        from safetensors import safe_open

        directory = ADAPTERS / adapter
        weights = directory / "adapter_model.safetensors"
        # Read the safetensors metadata before any upload to catch interrupted downloads.
        with safe_open(str(weights), framework="numpy") as tensors:
            if not tensors.keys():
                raise ValueError("The adapter contains no tensors.")
        digest = hashlib.sha256((directory / "adapter_config.json").read_bytes())
        with weights.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        adapter_volume = modal.Volume.from_name("rl-dynamics-adapters", create_if_missing=True)
        remote_name = digest.hexdigest()
        with adapter_volume.batch_upload(force=True) as upload:
            for filename in required:
                upload.put_file(directory / filename, f"/{remote_name}/{filename}")
        adapter_mount = f"/adapters/{remote_name}"
        function = evaluate_rows.with_options(volumes={"/cache": cache, "/adapters": adapter_volume})
    tag = "adapter" if adapter else "frozen"
    output = ROOT / f"modal-{tag}-{dataset_path.stem}-cap-{max_tokens}-seed-{seed}-n-{len(rows)}.jsonl"
    if activations:
        output = output.with_stem(output.stem + f"-activations-layer-{layer if layer >= 0 else '75pct'}")
    if prompt_sparsity:
        output = ROOT / f"modal-{tag}-{dataset_path.stem}-prompt-sparsity-n-{len(rows)}.jsonl"
    results = []
    for row, archive in function.remote_gen(
        rows, adapter_mount, max_tokens, seed, activations, layer, prompt_sparsity,
    ):
        if archive is not None:
            directory = output.with_suffix("")
            directory.mkdir(exist_ok=True)
            path = directory / f"eval-{row['eval_index']}.npz"
            path.write_bytes(archive)
            row["activation_file"] = str(path.relative_to(ROOT))
        results.append(row)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results))
    if prompt_sparsity:
        print(f"Measured {len(results)} prompts. Saved {output.name}")
    else:
        print(f"Passed {sum(row['correct'] for row in results)}/{len(results)}. Saved {output.name}")
