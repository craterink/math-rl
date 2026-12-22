"""Select natural references and match synthetic completion lengths."""
from collections import defaultdict
from statistics import median

from tinker_workflows.evaluation.metrics import monotone_fit

from .schema import LengthSample


def select_panel(samples: list[LengthSample], group: str, size: int) -> tuple[list[int], float]:
    """Choose length quantiles among problems with two correct, uncapped draws."""
    lengths: dict[int, list[int]] = defaultdict(list)
    for sample in samples:
        if sample.group == group and sample.correct and not sample.capped:
            lengths[sample.eval_index].append(sample.completion_tokens)
    eligible = sorted((median(values), index) for index, values in lengths.items() if len(values) >= 2)
    if len(eligible) < size:
        raise ValueError(f"Need {size} eligible {group} problems, found {len(eligible)}.")
    selected = [eligible[int((position + 0.5) * len(eligible) / size)] for position in range(size)]
    return [index for _, index in selected], float(median(length for length, _ in selected))


def interpolate_size(target: float, pilot_lengths: dict[int, float]) -> float:
    """Interpolate the extension size between observed pilot medians."""
    sizes = sorted(pilot_lengths)
    fitted = monotone_fit([pilot_lengths[size] for size in sizes])
    for size, length in zip(sizes, fitted, strict=True):
        if length == target:
            return float(size)
    for left, right, low, high in zip(sizes, sizes[1:], fitted, fitted[1:]):
        if low < target < high:
            return left + (right - left) * (target - low) / (high - low)
    raise ValueError(f"Target length {target} is outside the pilot range; extend the pilot sizes.")


def pilot_medians(samples: list[LengthSample], sizes: tuple[int, ...]) -> dict[int, float]:
    """Take the median correct uncapped completion length at each pilot size."""
    lengths: dict[int, list[int]] = defaultdict(list)
    for sample in samples:
        if sample.correct and not sample.capped and sample.extension_size in sizes:
            lengths[sample.extension_size].append(sample.completion_tokens)
    if len(lengths) < 2:
        raise ValueError("Need correct uncapped samples at two or more pilot sizes")
    return {size: float(median(values)) for size, values in sorted(lengths.items())}
