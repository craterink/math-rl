"""Fine-tune a free Inkling 2 Mini LoRA policy on MATH with Tinker StableReinforce."""
import argparse
import asyncio
import json
import random
from pathlib import Path
from statistics import mean
from time import monotonic

import tinker
from transformers import AutoTokenizer

from datasets import load_dataset
from tinker_workflows.evaluation.protocol import SUFFIX, grade_visible, last_box

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TARGETS = ("mlp", "attn", "unembed")


def math_rows(level):
    data = load_dataset(
        "DigitalLearningGmbH/MATH-lighteval", "default", split="train",
        revision="0530c78699ea5e8eb5530600900e1f328b48acad",
    )
    rows = []
    seen = set()
    for index, item in enumerate(data):
        if item["level"] != f"Level {level}" or item["problem"] in seen:
            continue
        gold = last_box(item["solution"])
        if gold:
            seen.add(item["problem"])
            rows.append(dict(eval_index=index, question=item["problem"], gold_answer=gold))
    return rows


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


def visible_text(tokenizer, tokens):
    decoded = tokenizer.decode(tokens, skip_special_tokens=False)
    return decoded.rpartition("<|content_text|>")[2].split("<|end_message|>")[0]


def first_correct_box(tokenizer, tokens, gold):
    text = visible_text(tokenizer, tokens)
    start = 0
    while (start := text.find(r"\boxed{", start)) >= 0:
        depth = 1
        start += len(r"\boxed{")
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                prefix = text[:end + 1]
                if grade_visible(prefix, gold)[1]:
                    low, high = 1, len(tokens)
                    while low < high:
                        mid = (low + high) // 2
                        if visible_text(tokenizer, tokens[:mid]).startswith(prefix):
                            high = mid
                        else:
                            low = mid + 1
                    return low
                break
    return None


async def run(args):
    rng = random.Random(args.seed)
    rows = math_rows(args.level)
    if args.steps * args.groups_per_step + args.eval_examples > len(rows):
        raise ValueError("Requested training and validation samples exceed the selected MATH level.")
    rng.shuffle(rows)
    eval_rows = rows[:args.eval_examples]
    train_rows = rows[args.eval_examples:]
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL.split(":")[0], revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
    )
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens, temperature=1.0,
        stop=[tokenizer.eos_token_id],
    )
    budgets = sorted(set(args.eval_budgets or [args.max_tokens]))
    validation_params = tinker.SamplingParams(
        max_tokens=max(budgets), temperature=1.0, stop=[tokenizer.eos_token_id], seed=args.seed,
    )
    args.run_dir.mkdir(parents=True, exist_ok=False)
    settings = {**vars(args), "run_dir": str(args.run_dir), "model": MODEL, "loss": "stable_reinforce",
                "experiment_config": str(args.experiment_config) if args.experiment_config else None,
                "validation_indices": [row["eval_index"] for row in eval_rows]}
    (args.run_dir / "config.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
    concurrency = asyncio.Semaphore(16)

    async def sample(sampler, row, count, sampling_params=params):
        messages = [{"role": "user", "content": row["question"] + SUFFIX}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = tokenizer.encode(rendered, add_special_tokens=False)
        async with concurrency:
            result = await sampler.sample(
                prompt=tinker.ModelInput.from_ints(prompt), num_samples=count, sampling_params=sampling_params,
            )
        rewards = []
        for sequence in result.sequences:
            visible = visible_text(tokenizer, sequence.tokens)
            rewards.append(float(grade_visible(visible, row["gold_answer"])[1]))
        return prompt, result.sequences, rewards

    async def held_out(sampler, step):
        groups = await asyncio.gather(*(sample(sampler, row, 1, validation_params) for row in eval_rows))
        errors = {budget: [] for budget in budgets}
        with (args.run_dir / "validation.jsonl").open("a") as output:
            for row, (prompt, sequences, _) in zip(eval_rows, groups, strict=True):
                sequence = sequences[0]
                first = first_correct_box(tokenizer, sequence.tokens, row["gold_answer"])
                for budget in budgets:
                    tokens = sequence.tokens[:budget]
                    correct = grade_visible(visible_text(tokenizer, tokens), row["gold_answer"])[1]
                    errors[budget].append(int(not correct))
                    item = dict(step=step, index=row["eval_index"], prompt_tokens=len(prompt),
                                budget=budget, tokens=len(tokens), correct=bool(correct),
                                first_correct_box=first if first and first <= budget else None,
                                capped=len(sequence.tokens) > budget or sequence.stop_reason == "length")
                    print(json.dumps(item), file=output)
        return {str(budget): mean(values) for budget, values in errors.items()}

    async def training_groups(service):
        if not args.screen_cache:
            for row in train_rows:
                yield row
            return

        # Screen only training examples, with a frozen model and fresh on-policy draws later.
        frozen = None
        cache = args.screen_cache / f"level-{args.level}-seed-{args.seed}-cap-{args.max_tokens}.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        scores = json.loads(cache.read_text()) if cache.exists() else {}
        for start in range(0, len(train_rows), 16):
            block = train_rows[start:start + 16]
            missing = [row for row in block if str(row["eval_index"]) not in scores]
            if missing:
                if frozen is None:
                    frozen = await service.create_sampling_client(base_model=MODEL)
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
        raise RuntimeError("Insufficient mixed-reward questions at this level")

    with tinker.ServiceClient() as service, (args.run_dir / "metrics.jsonl").open("w", buffering=1) as log:
        trainer = await service.create_lora_training_client(
            base_model=MODEL, rank=args.rank, seed=args.seed,
            train_mlp="mlp" in args.targets, train_attn="attn" in args.targets,
            train_unembed="unembed" in args.targets,
        )
        sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=True)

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
                        datums.append(training_datum(prompt, sequence, reward - group_reward))
                        sampled_tokens += len(sequence.tokens)
            update_start = monotonic()
            loss = None
            if datums:
                result = await trainer.forward_backward(datums, loss_fn="stable_reinforce")
                loss = float(result.metrics["loss:sum"]) / sampled_tokens
                await trainer.optim_step(tinker.AdamParams(learning_rate=args.learning_rate))
                update_seconds = monotonic() - update_start
                optimizer_updates += 1
                sampler = await trainer.save_weights_and_get_sampling_client(record_stability_info=True)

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
                    {"model": MODEL, "sampler_checkpoint": weights.path, "few_shot": "off"},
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
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--no-save", dest="save", action="store_false", help="Skip persistent checkpoints")
    parser.add_argument("--eval-budgets", nargs="+", type=int, help="Grade prefixes of one validation draw")
    parser.add_argument("--screen-cache", type=Path, help="Shared frozen-model screen for a matched sweep")
    args = parser.parse_args(argv)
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
