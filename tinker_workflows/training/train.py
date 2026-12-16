"""Train a LoRA adapter with reinforcement learning on math reasoning problems."""
import argparse
import asyncio
import json
import random
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import monotonic

import tinker
from transformers import AutoTokenizer

from tinker_workflows.evaluation.benchmarks import BENCHMARKS, LEVEL_BENCHMARKS, load_benchmark
from tinker_workflows.evaluation.formatting import FORMATTERS
from tinker_workflows.evaluation.protocol import load_dataset, load_few_shot
from tinker_workflows.evaluation.rendering import Renderer
from tinker_workflows.training.model_io import (
    DEFAULT_MARKERS, DEFAULT_MODEL, DEFAULT_REVISION, DEFAULT_ROLLOUT, DEFAULT_TOKENIZER, decode_response,
)

DEFAULT_BENCHMARK = "math_lighteval"
DEFAULT_LEVEL = 5
LOSSES = ("importance_sampling", "ppo", "cispo", "dro", "gspo", "stable_reinforce")
TARGETS = ("mlp", "attn", "unembed")


def training_datum(prompt, sequence, advantage, *, record_stability):
    completion = sequence.tokens
    if not completion:
        raise ValueError("RL training requires a nonempty rollout.")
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
    if not record_stability:
        return datum
    sequence_id = sequence.sequence_id
    if not sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")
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


def screen_path(args, examples, dataset_key):
    filename = f"level-{args.level}-seed-{args.seed}-cap-{args.max_tokens}.json"
    rollout = (args.model, args.tokenizer, args.tokenizer_revision, args.response_start, args.response_end)
    model_key = None if rollout == DEFAULT_ROLLOUT else rollout
    if dataset_key or model_key or args.answer_format != "boxed" or examples or args.nudge:
        payload = json.dumps([dataset_key, model_key, args.answer_format, examples, args.nudge],
                             sort_keys=True).encode()
        filename = f"{sha256(payload).hexdigest()[:16]}-{filename}"
    return args.screen_cache / filename


async def run(args):
    rng = random.Random(args.seed)
    if args.dataset:
        rows = load_dataset(args.dataset)
    else:
        rows = load_benchmark(args.benchmark, split=args.split, level=args.level)
    original_dataset = args.benchmark == DEFAULT_BENCHMARK and args.split == "train"
    dataset_key = None
    if args.screen_cache and not original_dataset:
        dataset_key = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if args.steps * args.groups_per_step + args.eval_examples > len(rows):
        raise ValueError("Requested training and validation samples exceed the selected dataset.")
    rng.shuffle(rows)
    eval_rows = rows[:args.eval_examples]
    train_rows = rows[args.eval_examples:]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision)
    decode_visible = partial(decode_response, tokenizer, start=args.response_start, end=args.response_end)
    stop = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    params = tinker.SamplingParams(max_tokens=args.max_tokens, temperature=1.0, stop=stop)
    budgets = sorted(set(args.eval_budgets or [args.max_tokens]))
    validation_params = tinker.SamplingParams(
        max_tokens=max(budgets), temperature=1.0, stop=stop, seed=args.seed,
    )
    record_stability = args.loss == "stable_reinforce"
    formatter = FORMATTERS[args.answer_format]
    examples = load_few_shot(args.few_shot, Path.cwd(), formatter)
    renderer = Renderer(formatter, few_shot=examples, nudges=args.nudge)
    concurrency = asyncio.Semaphore(16)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), "validation_indices": [row["eval_index"] for row in eval_rows]}
    (args.run_dir / "config.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")

    async def sample(sampler, row, count, sampling_params=params):
        messages = renderer.render(row["question"])
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        async with concurrency:
            result = await sampler.sample(
                prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=sampling_params,
            )
        rewards = []
        for sequence in result.sequences:
            visible = decode_visible(sequence.tokens)
            rewards.append(float(formatter.grade(visible, row["gold_answer"])[1]))
        return prompt, result.sequences, rewards

    async def held_out(sampler, step):
        groups = await asyncio.gather(*(sample(sampler, row, 1, validation_params) for row in eval_rows))
        errors = {budget: [] for budget in budgets}
        with (args.run_dir / "validation.jsonl").open("a") as output:
            for row, (prompt, sequences, _) in zip(eval_rows, groups, strict=True):
                sequence = sequences[0]
                metrics = formatter.validation_metrics(sequence.tokens, row["gold_answer"], decode_visible, budgets)
                for budget in budgets:
                    tokens = sequence.tokens[:budget]
                    correct = formatter.grade(decode_visible(tokens), row["gold_answer"])[1]
                    errors[budget].append(int(not correct))
                    item = dict(step=step, index=row["eval_index"], prompt_tokens=len(prompt),
                                budget=budget, tokens=len(tokens), correct=bool(correct),
                                capped=len(sequence.tokens) > budget or sequence.stop_reason == "length")
                    item.update(metrics.get(budget, {}))
                    print(json.dumps(item), file=output)
        return {str(budget): mean(values) for budget, values in errors.items()}

    async def training_groups(service):
        if not args.screen_cache:
            for row in train_rows:
                yield row
            return

        # Screen only training examples, with a frozen model and fresh on-policy draws later.
        frozen = None
        cache = screen_path(args, examples, dataset_key)
        cache.parent.mkdir(parents=True, exist_ok=True)
        scores = json.loads(cache.read_text()) if cache.exists() else {}
        for start in range(0, len(train_rows), 16):
            block = train_rows[start:start + 16]
            missing = [row for row in block if str(row["eval_index"]) not in scores]
            if missing:
                if frozen is None:
                    frozen = await service.create_sampling_client(base_model=args.model)
                draws = await asyncio.gather(*(sample(frozen, row, 4) for row in missing))
                for row, (_, _, rewards) in zip(missing, draws, strict=True):
                    scores[str(row["eval_index"])] = int(sum(rewards))
                pending = cache.with_suffix(".tmp")
                pending.write_text(json.dumps(scores))
                pending.replace(cache)
                print(f"Screened {len(scores)} questions, {sum(0 < n < 4 for n in scores.values())} mixed", flush=True)
            for row in block:
                if 0 < scores[str(row["eval_index"])] < 4:
                    yield row
        raise RuntimeError("Insufficient mixed-reward questions in the selected dataset")

    with tinker.ServiceClient() as service, (args.run_dir / "metrics.jsonl").open("w", buffering=1) as log:
        trainer = await service.create_lora_training_client(
            base_model=args.model, rank=args.rank, seed=args.seed,
            train_mlp="mlp" in args.targets, train_attn="attn" in args.targets,
            train_unembed="unembed" in args.targets,
        )
        sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=record_stability)

        def record(**metrics):
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            print(line, flush=True)

        initial = await held_out(sampler, 0)
        record(step=0, optimizer_updates=0, eval_error=initial[str(budgets[0])], errors_by_budget=initial)
        candidates = training_groups(service)
        optimizer_updates = 0
        for index in range(args.steps):
            rows = [await anext(candidates) for _ in range(args.groups_per_step)]
            batches = await asyncio.gather(*(sample(sampler, row, args.group_size) for row in rows))
            datums, rewards, sampled_tokens = [], [], 0
            for prompt, sequences, group_rewards in batches:
                group_reward = mean(group_rewards)
                rewards.extend(group_rewards)
                if 0 < group_reward < 1:
                    for sequence, reward in zip(sequences, group_rewards, strict=True):
                        datums.append(training_datum(
                            prompt, sequence, reward - group_reward, record_stability=record_stability,
                        ))
                        sampled_tokens += len(sequence.tokens)
            update_start = monotonic()
            loss = None
            if datums:
                result = await trainer.forward_backward(datums, loss_fn=args.loss)
                loss = float(result.metrics["loss:sum"]) / sampled_tokens
                await trainer.optim_step(tinker.AdamParams(learning_rate=args.learning_rate))
                update_seconds = monotonic() - update_start
                optimizer_updates += 1
                sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=record_stability)

            step = index + 1
            eval_error = await held_out(sampler, step) if step % args.eval_every == 0 or step == args.steps else None
            record(
                step=step, optimizer_updates=optimizer_updates, train_indices=[r["eval_index"] for r in rows],
                update_seconds=update_seconds if datums else None, train_loss_per_sampled_token=loss,
                train_error=1.0 - mean(rewards), errors_by_budget=eval_error,
                eval_error=eval_error[str(budgets[0])] if eval_error else None,
                train_rollouts=len(rewards), trained_rollouts=len(datums), trained_sampled_tokens=sampled_tokens,
            )
        if not args.save:
            return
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
                    {"model": args.model, "sampler_checkpoint": weights.path, "few_shot": "off"},
                    config, indent=2,
                )
                config.write("\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--experiment-config", type=Path, help="Write a new private chat config after saving the sampler")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--eval-examples", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Tinker base model ID")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer ID or local path")
    parser.add_argument("--tokenizer-revision", help="Override the tokenizer revision")
    parser.add_argument("--response-start", help="Decode only after the last occurrence of this marker")
    parser.add_argument("--response-end", help="Decode only before this marker")
    parser.add_argument("--loss", choices=LOSSES,
                        help="Tinker policy-gradient loss")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=0)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--benchmark", choices=BENCHMARKS)
    data.add_argument("--dataset", type=Path, help="Math questions and gold answers in shared JSONL format")
    parser.add_argument("--split", help="Split to load for a named benchmark (default: train)")
    parser.add_argument("--level", type=int, choices=range(1, 6))
    parser.add_argument("--answer-format", choices=FORMATTERS, default="boxed")
    parser.add_argument("--few-shot", default="off", metavar="default|off|FILE")
    parser.add_argument("--nudge", action="append", default=[], help="Append a prompt instruction")
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--no-save", dest="save", action="store_false", help="Skip persistent checkpoints")
    parser.add_argument("--eval-budgets", nargs="+", type=int, help="Grade prefixes of one validation draw")
    parser.add_argument("--screen-cache", type=Path, help="Shared frozen-model screen for a matched sweep")
    args = parser.parse_args(argv)
    if args.dataset:
        if args.split or args.level is not None:
            parser.error("--split and --level require a named benchmark")
    else:
        if args.benchmark is None:
            args.benchmark = DEFAULT_BENCHMARK
            if args.level is None:
                args.level = DEFAULT_LEVEL
        args.split = args.split or "train"
        if args.level is not None and args.benchmark not in LEVEL_BENCHMARKS:
            parser.error("--level requires a benchmark with difficulty labels")
    args.tokenizer = args.tokenizer or args.model.split(":", 1)[0]
    if args.model == DEFAULT_MODEL:
        if args.tokenizer == DEFAULT_TOKENIZER and args.tokenizer_revision is None:
            args.tokenizer_revision = DEFAULT_REVISION
        if args.response_start is None and args.response_end is None:
            args.response_start, args.response_end = DEFAULT_MARKERS
        args.loss = args.loss or "stable_reinforce"
    args.loss = args.loss or "importance_sampling"
    if args.eval_budgets and min(args.eval_budgets) < 1:
        parser.error("Evaluation budgets must be positive")
    if args.group_size < 2 or min(
        args.steps, args.groups_per_step, args.eval_examples, args.eval_every, args.max_tokens, args.rank,
    ) < 1 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use positive run parameters and a group size of at least two.")
    if args.experiment_config:
        if not args.save:
            parser.error("--experiment-config requires checkpoint saving")
        if not args.experiment_config.name.endswith(".local.json"):
            parser.error("--experiment-config must end in .local.json")
        if args.experiment_config.exists() or not args.experiment_config.parent.is_dir():
            parser.error("--experiment-config must name a new file in an existing directory")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
