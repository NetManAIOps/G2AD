"""Strict answer parsing and the Standard-F1 and Range-F1 evaluators."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from math import inf, isfinite
from typing import Iterable, Sequence

import numpy as np

from .inspect import Prediction, is_strict_integer


ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)
THINK_BLOCK = re.compile(r"<think>(?:(?!</?think>).)+</think>", flags=re.DOTALL)
Interval = tuple[int, int]


@dataclass(frozen=True)
class ParseOutcome:
    valid: bool
    predictions: tuple[Prediction, ...] = ()
    error: str | None = None


def parse_answer(text: str, sequence_length: int | None = None) -> ParseOutcome:
    """Parse one terminal answer, optionally preceded by one reasoning block."""

    if not isinstance(text, str):
        return ParseOutcome(False, error="completion_not_string")
    matches = list(ANSWER_BLOCK.finditer(text))
    if len(matches) != 1:
        return ParseOutcome(False, error="answer_block_count")
    prefix = text[: matches[0].start()].strip()
    suffix = text[matches[0].end() :].strip()
    if suffix:
        return ParseOutcome(False, error="text_outside_answer")
    if prefix and THINK_BLOCK.fullmatch(prefix) is None:
        return ParseOutcome(False, error="invalid_reasoning_prefix")

    try:
        value = ast.literal_eval(matches[0].group(1).strip())
    except (SyntaxError, ValueError):
        return ParseOutcome(False, error="invalid_tuple_list")
    if not isinstance(value, list):
        return ParseOutcome(False, error="answer_not_list")

    predictions: list[Prediction] = []
    for item in value:
        if not isinstance(item, tuple) or len(item) != 4:
            return ParseOutcome(False, error="item_not_four_tuple")
        start, end, pattern, amplitude = item
        if not is_strict_integer(start) or not is_strict_integer(end):
            return ParseOutcome(False, error="non_integer_bounds")
        try:
            prediction = Prediction(start, end, pattern, amplitude)
        except ValueError:
            return ParseOutcome(False, error="invalid_prediction_field")
        if sequence_length is not None and prediction.end >= sequence_length:
            return ParseOutcome(False, error="bounds_outside_series")
        predictions.append(prediction)

    if any(
        (right.start, right.end) < (left.start, left.end)
        for left, right in zip(predictions, predictions[1:])
    ):
        return ParseOutcome(False, error="intervals_not_sorted")
    return ParseOutcome(True, predictions=tuple(predictions))


def format_answer(predictions: Sequence[Prediction]) -> str:
    """Serialize predictions in the strict terminal format."""

    ordered = sorted(predictions, key=lambda item: (item.start, item.end))
    fields = [
        (
            f"({item.start}, {item.end}, "
            f"{json.dumps(item.pattern, ensure_ascii=True)}, {float(item.amplitude):g})"
        )
        for item in ordered
    ]
    return "<answer>\n[" + ", ".join(fields) + "]\n</answer>"


@dataclass(frozen=True)
class MetricResult:
    standard_f1: float
    range_f1: float


@dataclass(frozen=True)
class OracleMetric:
    score: float
    threshold: float | None


@dataclass(frozen=True)
class EvaluationResult:
    raw: MetricResult
    oracle_standard_f1: OracleMetric
    oracle_range_f1: OracleMetric

    def to_dict(self) -> dict[str, object]:
        def threshold_value(value: float | None) -> float | str | None:
            if value is None or isfinite(value):
                return value
            return "+inf" if value > 0 else "-inf"

        return {
            "raw": {
                "standard_f1": self.raw.standard_f1,
                "range_f1": self.raw.range_f1,
            },
            "oracle": {
                "standard_f1": {
                    "score": self.oracle_standard_f1.score,
                    "threshold": threshold_value(self.oracle_standard_f1.threshold),
                },
                "range_f1": {
                    "score": self.oracle_range_f1.score,
                    "threshold": threshold_value(self.oracle_range_f1.threshold),
                },
            },
        }


def _intervals(items: Iterable[Prediction | Sequence[int]]) -> list[Interval]:
    intervals: list[Interval] = []
    for item in items:
        if isinstance(item, Prediction):
            start, end = item.start, item.end
        else:
            if len(item) < 2:
                raise ValueError("Each interval requires start and end.")
            start, end = int(item[0]), int(item[1])
        if start < 0 or end < start:
            raise ValueError("Intervals must use valid non-negative inclusive bounds.")
        intervals.append((start, end))
    return intervals


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge overlapping or adjacent inclusive intervals."""

    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _binary_mask(intervals: Iterable[Interval], sequence_length: int) -> np.ndarray:
    mask = np.zeros(sequence_length, dtype=np.bool_)
    for start, end in intervals:
        if end >= sequence_length:
            raise ValueError("An interval exceeds the sequence length.")
        mask[start : end + 1] = True
    return mask


def _harmonic_mean(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def standard_f1(
    truth: Iterable[Prediction | Sequence[int]],
    predictions: Iterable[Prediction | Sequence[int]],
    sequence_length: int,
) -> float:
    """Compute point-wise F1 without applying a range margin."""

    true_mask = _binary_mask(_intervals(truth), sequence_length)
    pred_mask = _binary_mask(_intervals(predictions), sequence_length)
    if not true_mask.any() and not pred_mask.any():
        return 1.0
    true_positive = int(np.logical_and(true_mask, pred_mask).sum())
    false_positive = int(np.logical_and(~true_mask, pred_mask).sum())
    false_negative = int(np.logical_and(true_mask, ~pred_mask).sum())
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    return _harmonic_mean(precision, recall)


def _overlap_length(left: Interval, right: Interval) -> int:
    return max(0, min(left[1], right[1]) - max(left[0], right[0]) + 1)


def range_f1(
    truth: Iterable[Prediction | Sequence[int]],
    predictions: Iterable[Prediction | Sequence[int]],
    sequence_length: int,
) -> float:
    """Compute existence-reward recall and flat-overlap precision for ranges."""

    true_ranges = merge_intervals(_intervals(truth))
    pred_ranges = merge_intervals(_intervals(predictions))
    if not true_ranges and not pred_ranges:
        return 1.0
    if not true_ranges or not pred_ranges:
        return 0.0

    precision_terms: list[float] = []
    for predicted in pred_ranges:
        length = predicted[1] - predicted[0] + 1
        covered = sum(_overlap_length(predicted, actual) for actual in true_ranges)
        precision_terms.append(min(1.0, covered / length))
    precision = float(np.mean(precision_terms))
    recall = float(
        np.mean(
            [
                any(_overlap_length(actual, predicted) > 0 for predicted in pred_ranges)
                for actual in true_ranges
            ]
        )
    )
    return _harmonic_mean(precision, recall)


def _evaluate_at_threshold(
    truth: list[Interval],
    predictions: Sequence[Prediction],
    sequence_length: int,
    threshold: float,
) -> MetricResult:
    selected = [item for item in predictions if item.amplitude >= threshold]
    return MetricResult(
        standard_f1=standard_f1(truth, selected, sequence_length),
        range_f1=range_f1(truth, selected, sequence_length),
    )


def evaluate_predictions(
    truth: Iterable[Prediction | Sequence[int]],
    predictions: Sequence[Prediction],
    sequence_length: int,
) -> EvaluationResult:
    """Evaluate Raw predictions and independent oracle amplitude sweeps."""

    truth_list = merge_intervals(_intervals(truth))
    prediction_list = list(predictions)
    raw = _evaluate_at_threshold(
        truth_list,
        prediction_list,
        sequence_length,
        threshold=-inf,
    )
    thresholds = (
        sorted({float(item.amplitude) for item in prediction_list}) + [inf]
        if prediction_list
        else [-inf]
    )
    candidates = [
        (
            threshold,
            _evaluate_at_threshold(
                truth_list,
                prediction_list,
                sequence_length,
                threshold,
            ),
        )
        for threshold in thresholds
    ]
    # Thresholds are scanned in ascending order and ties retain the first
    # strict improvement, matching the evaluator used for the paper.
    best_standard: tuple[float | None, MetricResult] = (
        None,
        MetricResult(0.0, 0.0),
    )
    best_range: tuple[float | None, MetricResult] = (
        None,
        MetricResult(0.0, 0.0),
    )
    for candidate in candidates:
        if candidate[1].standard_f1 > best_standard[1].standard_f1:
            best_standard = candidate
        if candidate[1].range_f1 > best_range[1].range_f1:
            best_range = candidate
    if prediction_list:
        if best_standard[0] is None:
            best_standard = (-inf, best_standard[1])
        if best_range[0] is None:
            best_range = (-inf, best_range[1])
    return EvaluationResult(
        raw=raw,
        oracle_standard_f1=OracleMetric(
            best_standard[1].standard_f1,
            best_standard[0],
        ),
        oracle_range_f1=OracleMetric(
            best_range[1].range_f1,
            best_range[0],
        ),
    )
