"""Fine-tune a Qwen3.5-4B LoRA policy on GSM8K with Tinker StableReinforce."""
import argparse
import asyncio
import json
import random
from pathlib import Path
from statistics import mean

import tinker
from transformers import AutoTokenizer

from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.protocol import FEWSHOT, MODEL, SUFFIX, grade_completion


def training_datum(prompt, sequence, advantage):
    completion = sequence.tokens
    sequence_id = sequence.sequence_id
    if not sequence_id or not completion:
        raise ValueError("StableReinforce requires a nonempty recorded rollout.")
    tokens = prompt + completion
    prefix_length = len(prompt) - 1
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "logprobs": [0.0] * prefix_length + sequence.logprobs,
            "advantages": [0.0] * prefix_length + [advantage] * len(completion),
        },
    )
    return datum.with_provenance(
        model_input=[
            tinker.PromptProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(prompt)),
            tinker.SampledProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(completion) - 1),
        ],
        loss_fn_inputs=[
            tinker.PromptProvenanceSpan(sequence_id=sequence_id, offset=1, length=prefix_length),
            tinker.SampledProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(completion)),
        ],
    )


async def run(args):
    rng = random.Random(args.seed)
    rows = load_benchmark("gsm8k", split="train")
    if args.steps * args.groups_per_step + args.eval_examples > len(rows):
        raise ValueError("Requested training and validation samples exceed the GSM8K training split.")
    rng.shuffle(rows)
    eval_rows = rows[:args.eval_examples]
    train_rows = rows[args.eval_examples:]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens, temperature=1.0,
        stop=[tokenizer.convert_tokens_to_ids("<|im_end|>")],
    )
    args.run_dir.mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), "run_dir": str(args.run_dir), "model": MODEL, "loss": "stable_reinforce",
                "experiment_config": str(args.experiment_config) if args.experiment_config else None,
                "validation_indices": [row["eval_index"] for row in eval_rows]}
    (args.run_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    concurrency = asyncio.Semaphore(16)

    async def sample(sampler, row, count):
        messages = FEWSHOT + [{"role": "user", "content": row["question"] + SUFFIX}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        async with concurrency:
            result = await sampler.sample(
                prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=params,
            )
        rewards = []
        for sequence in result.sequences:
            decoded = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
            rewards.append(float(grade_completion(decoded, row["gold_answer"])[1]))
        return prompt, result.sequences, rewards

    async def held_out(sampler):
        groups = await asyncio.gather(*(sample(sampler, row, 1) for row in eval_rows))
        return 1.0 - mean(rewards[0] for _, _, rewards in groups)

    with tinker.ServiceClient() as service, (args.run_dir / "metrics.jsonl").open("w", buffering=1) as log:
        trainer = await service.create_lora_training_client(base_model=MODEL, rank=args.rank, seed=args.seed)
        sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=True)

        def record(**metrics):
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            print(line, flush=True)

        record(step=0, optimizer_updates=0, eval_error=await held_out(sampler))
        optimizer_updates = 0
        for index in range(args.steps):
            start = index * args.groups_per_step
            rows = train_rows[start:start + args.groups_per_step]
            batches = await asyncio.gather(*(sample(sampler, row, args.group_size) for row in rows))
            datums, rewards, sampled_tokens = [], [], 0
            for prompt, sequences, group_rewards in batches:
                group_reward = mean(group_rewards)
                rewards.extend(group_rewards)
                if 0 < group_reward < 1:
                    for sequence, reward in zip(sequences, group_rewards, strict=True):
                        datums.append(training_datum(prompt, sequence, reward - group_reward))
                        sampled_tokens += len(sequence.tokens)
            loss = None
            if datums:
                result = await trainer.forward_backward(datums, loss_fn="stable_reinforce")
                loss = float(result.metrics["loss:sum"]) / sampled_tokens
                await trainer.optim_step(tinker.AdamParams(learning_rate=args.learning_rate))
                optimizer_updates += 1
                sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=True)

            step = index + 1
            eval_error = await held_out(sampler) if step % args.eval_every == 0 or step == args.steps else None
            record(
                step=step, optimizer_updates=optimizer_updates, train_loss_per_sampled_token=loss,
                train_error=1.0 - mean(rewards), eval_error=eval_error,
                train_rollouts=len(rewards), trained_rollouts=len(datums), trained_sampled_tokens=sampled_tokens,
            )
        state = await trainer.save_state("final")
        checkpoints = {"training_state": state.path}
        manifest = args.run_dir / "checkpoints.json"
        manifest.write_text(json.dumps(checkpoints, indent=2) + "\n")
        weights = await trainer.save_weights_for_sampler("final")
        checkpoints["sampler"] = weights.path
        # Preserve the state URI if writing the expanded manifest fails.
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(checkpoints, indent=2) + "\n")
        pending.replace(manifest)
        if args.experiment_config:
            with args.experiment_config.open("x") as config:
                json.dump(
                    {"model": MODEL, "sampler_checkpoint": weights.path, "few_shot": "default"},
                    config, indent=2,
                )
                config.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment-config", type=Path, help="Write a new private chat config after saving the sampler")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--eval-examples", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.group_size < 2 or min(
        args.steps, args.groups_per_step, args.eval_examples, args.eval_every, args.max_tokens, args.rank,
    ) < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use positive run parameters and a group size of at least two.")
    if args.experiment_config:
        if not args.experiment_config.name.endswith(".local.json"):
            parser.error("--experiment-config must end in .local.json")
        if args.experiment_config.exists() or not args.experiment_config.parent.is_dir():
            parser.error("--experiment-config must name a new file in an existing directory")
    asyncio.run(run(args))
