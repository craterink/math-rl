"""Measure Adam updates on a local LoRA policy and replay its gradients."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STEPS = 160
LR = 0.03
BASE = (0.9, 0.95, LR)
SWEEPS = {
    "beta1": (0.0, 0.9, 0.98),
    "beta2": (0.5, 0.95, 0.999),
    "learning rate": (LR / 4, LR, LR * 4),
}


class Adam:
    def __init__(self, beta1, beta2, lr):
        self.beta1, self.beta2, self.lr = beta1, beta2, lr
        self.step = 0
        self.mean = 0.0
        self.square = 0.0

    def update(self, gradient):
        self.step += 1
        self.mean = self.beta1 * self.mean + (1 - self.beta1) * gradient
        self.square = self.beta2 * self.square + (1 - self.beta2) * gradient**2
        mean = self.mean / (1 - self.beta1**self.step)
        rms = np.sqrt(self.square / (1 - self.beta2**self.step))
        return -self.lr * mean / (rms + 1e-12)


def probabilities(logits):
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def train(config):
    rng = np.random.default_rng(437)
    operations, x, y = np.indices((2, 7, 7)).reshape(3, -1)
    targets = np.where(operations == 0, x + y, x * y) % 7
    # Each question uses fixed random features. A and B are the only trainable tensors.
    features = np.tanh(rng.normal(size=(len(targets), 24)))
    frozen = rng.normal(scale=0.1, size=(24, 7))
    left = rng.normal(scale=0.12, size=(24, 4))
    right = np.zeros((4, 7))
    left_optim, right_optim = Adam(*config), Adam(*config)
    train_ids = np.arange(len(targets))
    gradients, updates, accuracy = [], [], []
    for step in range(STEPS):
        # Alternate the common operation, prompting changes in gradient statistics.
        phase = (step // 40) % 2
        weights = np.where(operations[train_ids] == phase, 9.0, 1.0)
        questions = rng.choice(train_ids, size=16, p=weights / weights.sum())
        batch = features[questions]
        hidden = batch @ left
        probs = probabilities(batch @ frozen + hidden @ right)
        uniforms = rng.random((len(questions), 8))
        draws = (uniforms[..., None] > probs.cumsum(axis=-1)[:, None, :]).sum(axis=-1)
        rewards = (draws == targets[questions, None]).astype(float)
        advantage = rewards - rewards.mean(axis=-1, keepdims=True)
        # Negative on-policy score-function gradient with a group-centered reward.
        d_logits = -np.einsum("ij,ijk->ik", advantage, np.eye(7)[draws] - probs[:, None, :])
        d_logits /= advantage.size
        gradient = hidden.T @ d_logits
        left_grad = batch.T @ (d_logits @ right.T)
        gradients.append(gradient)
        update = right_optim.update(gradient)
        updates.append(update)
        right += update
        left += left_optim.update(left_grad)
        current_probs = probabilities(features @ (frozen + left @ right))
        accuracy.append(current_probs[train_ids, targets].mean())
    return np.array(gradients), np.array(updates), np.array(accuracy)


def cosine(first, second):
    first = first.reshape(len(first), -1)
    second = second.reshape(len(second), -1)
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    return np.divide((first * second).sum(axis=1), denominator,
                     out=np.full(len(first), np.nan), where=denominator != 0)


def rolling(values, window=9):
    return np.array([np.nanmedian(values[max(0, i - window + 1):i + 1])
                     if np.isfinite(values[max(0, i - window + 1):i + 1]).any() else np.nan
                     for i in range(len(values))])


def replay(config, gradients):
    adam = Adam(*config)
    return np.array([adam.update(gradient) for gradient in gradients])


def plot(output):
    gradients, baseline_updates, _ = train(BASE)
    np.testing.assert_allclose(replay(BASE, gradients), baseline_updates)
    figure, axes = plt.subplots(4, 3, figsize=(12, 8), sharex=True, layout="constrained")
    colors = ("#3366a6", "#272730", "#b8452b")
    labels = ("Step size (Frobenius norm)", "Cosine with −gradient",
              "Cosine with previous update", "Live expected training success")
    for number, (param, values) in enumerate(SWEEPS.items()):
        for value, color in zip(values, colors):
            config = list(BASE)
            config[number] = value
            delta = replay(config, gradients)
            if number == 2:
                np.testing.assert_allclose(delta, baseline_updates * (value / LR), atol=1e-14)
            norms = np.linalg.norm(delta, axis=(1, 2))
            grad_cos = cosine(delta, -gradients)
            turn_cos = cosine(delta[1:], delta[:-1])
            _, _, accuracy = train(config)
            axes[0, number].plot(np.arange(1, STEPS + 1), rolling(norms), label=f"{value:g}", color=color)
            axes[1, number].plot(np.arange(1, STEPS + 1), rolling(grad_cos), color=color)
            axes[2, number].plot(np.arange(2, STEPS + 1), rolling(turn_cos), color=color)
            axes[3, number].plot(np.arange(1, STEPS + 1), rolling(accuracy), color=color)
            print(f"{param} {value:g} | {np.median(norms):.4f} | {norms.max():.4f} | "
                  f"{np.abs(delta).max():.4f} | {np.nanmedian(grad_cos):.3f} | "
                  f"{np.nanmedian(turn_cos):.3f} | {accuracy[-1]:.3f}")
        axes[0, number].set_title(param)
        axes[0, number].set_yscale("log")
        axes[0, number].legend(frameon=False, fontsize=9)
        axes[-1, number].set_xlabel("Optimizer step")
        for axis in axes[:, number]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=0.2)
            for change in (41, 81, 121):
                axis.axvline(change, color="#a9a9a9", linestyle=":", linewidth=0.9)
    for axis, label in zip(axes[:, 0], labels):
        axis.set_ylabel(label)
    figure.suptitle("Adam on one LoRA factor • matched gradient replay and live local RL", fontsize=15)
    figure.savefig(output, metadata={"Date": None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams["svg.hashsalt"] = "adam-update-sweep"
    print("Arm | Median norm | Max norm | Max |coordinate| | Gradient cosine | Step cosine | Final expected training success")
    plot(args.output)
