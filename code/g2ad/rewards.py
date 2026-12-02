"""Reward components used by the Stage-2 group-relative objective."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .evaluate import THINK_BLOCK, parse_answer, range_f1, standard_f1
from .inspect import Prediction


def _text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    if isinstance(completion, (list, tuple)):
        for item in reversed(completion):
            if isinstance(item, dict) and item.get("role") == "assistant":
                return _text(item)
    return ""


def _one(value: Any, index: int) -> Any:
    return value[index] if isinstance(value, (list, tuple)) else value


def _pairs(completions: Sequence[Any], solution: Any, sequence_length: Any):
    for index, completion in enumerate(completions):
        length = int(_one(sequence_length, index))
        predicted = parse_answer(_text(completion), length)
        gold = parse_answer(str(_one(solution, index)), length)
        yield predicted, gold, length


def _f1(count: int, predicted: int, gold: int) -> float:
    if predicted == gold == 0:
        return 1.0
    precision = count / predicted if predicted else 0.0
    recall = count / gold if gold else 0.0
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def format_reward(completions, sequence_length=None, **kwargs) -> list[float]:
    """Reward the structured reasoning prefix used by training continuations."""

    values = []
    for completion in completions:
        text = _text(completion).strip()
        answer_position = text.find("<answer>")
        prefix = text[:answer_position].strip() if answer_position >= 0 else ""
        values.append(float(bool(prefix) and THINK_BLOCK.fullmatch(prefix) is not None))
    return values


def terminal_format_reward(completions, sequence_length=None, **kwargs) -> list[float]:
    """Reward a final answer without a subsequent tool call or extra text."""

    rewards = []
    for index, completion in enumerate(completions):
        text = _text(completion)
        length = int(_one(sequence_length, index)) if sequence_length is not None else None
        rewards.append(float("<tool_call>" not in text and parse_answer(text, length).valid))
    return rewards


def length_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards: list[float] = []
    for predicted, gold, _ in _pairs(completions, solution, sequence_length):
        if not predicted.valid or not gold.valid:
            rewards.append(0.0)
            continue
        denominator = max(1, len(predicted.predictions), len(gold.predictions))
        rewards.append(max(0.0, 1.0 - abs(len(predicted.predictions) - len(gold.predictions)) / denominator))
    return rewards


def _iou(left: Prediction, right: Prediction) -> float:
    overlap = max(0, min(left.end, right.end) - max(left.start, right.start) + 1)
    union = (left.end - left.start + 1) + (right.end - right.start + 1) - overlap
    return overlap / union if union else 0.0


def _matching(predicted: Sequence[Prediction], gold: Sequence[Prediction]) -> list[tuple[int, int]]:
    candidates = sorted(
        (
            (-_iou(left, right), left_index, right_index)
            for left_index, left in enumerate(predicted)
            for right_index, right in enumerate(gold)
            if _iou(left, right) > 0.0
        )
    )
    used_left: set[int] = set()
    used_right: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, left_index, right_index in candidates:
        if left_index not in used_left and right_index not in used_right:
            used_left.add(left_index)
            used_right.add(right_index)
            pairs.append((left_index, right_index))
    return pairs


def position_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards = []
    for predicted, gold, _ in _pairs(completions, solution, sequence_length):
        if not predicted.valid or not gold.valid:
            rewards.append(0.0)
            continue
        pairs = _matching(predicted.predictions, gold.predictions)
        matched = sum(_iou(predicted.predictions[i], gold.predictions[j]) >= 0.5 for i, j in pairs)
        rewards.append(_f1(matched, len(predicted.predictions), len(gold.predictions)))
    return rewards


def range_f1_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards = []
    for predicted, gold, length in _pairs(completions, solution, sequence_length):
        rewards.append(
            range_f1(gold.predictions, predicted.predictions, length)
            if predicted.valid and gold.valid
            else 0.0
        )
    return rewards


def standard_f1_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards = []
    for predicted, gold, length in _pairs(completions, solution, sequence_length):
        rewards.append(
            standard_f1(gold.predictions, predicted.predictions, length)
            if predicted.valid and gold.valid
            else 0.0
        )
    return rewards


def pattern_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards = []
    for predicted, gold, _ in _pairs(completions, solution, sequence_length):
        if not predicted.valid or not gold.valid:
            rewards.append(0.0)
            continue
        pairs = _matching(predicted.predictions, gold.predictions)
        correct = sum(
            predicted.predictions[i].pattern == gold.predictions[j].pattern for i, j in pairs
        )
        rewards.append(_f1(correct, len(predicted.predictions), len(gold.predictions)))
    return rewards


def amplitude_reward(completions, solution, sequence_length, **kwargs) -> list[float]:
    rewards = []
    for predicted, gold, _ in _pairs(completions, solution, sequence_length):
        if not predicted.valid or not gold.valid:
            rewards.append(0.0)
            continue
        pairs = _matching(predicted.predictions, gold.predictions)
        if not pairs and not predicted.predictions and not gold.predictions:
            rewards.append(1.0)
            continue
        scores = []
        for i, j in pairs:
            left = predicted.predictions[i].amplitude
            right = gold.predictions[j].amplitude
            scores.append(math.exp(-abs(left - right) / max(abs(right), 1e-6)))
        denominator = max(1, len(predicted.predictions), len(gold.predictions))
        rewards.append(sum(scores) / denominator)
    return rewards


def inspection_count_reward(completions, expected_inspections, environments=None, **kwargs) -> list[float]:
    rewards = []
    environments = environments or [None] * len(completions)
    for index, environment in enumerate(environments):
        expected = int(_one(expected_inspections, index))
        observed = int(getattr(environment, "inspection_count", 0))
        rewards.append(max(0.0, 1.0 - abs(observed - expected) / max(1, expected, observed)))
    return rewards


REWARD_FUNCTIONS = (
    format_reward,
    terminal_format_reward,
    length_reward,
    position_reward,
    range_f1_reward,
    standard_f1_reward,
    pattern_reward,
    amplitude_reward,
    inspection_count_reward,
)

REWARD_WEIGHTS = (0.05, 0.05, 0.05, 0.10, 0.25, 0.20, 0.10, 0.10, 0.10)
