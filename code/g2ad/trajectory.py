"""Construction of Stage-1, warm-up, GRPO, and evaluation records."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .data_engine import SyntheticSeries
from .evaluate import format_answer
from .inspect import InspectExecutor, InspectRequest, Prediction, interval_iou
from .prompting import append_output_format_guide
from .render import render_global


TASK_TEMPLATE = """[Timeseries Information]
Sequence Length: {sequence_length}
Sampling Interval: {sampling_interval_seconds} seconds

[Task Description]
Please perform anomaly detection analysis on the following time series data:

Time Series Data: <ts><ts/>

Step 1: please identify the characteristics of the input time series (trend, seasonal, frequency, noise).
Step 2: please identify the anomaly patterns of the time series, providing the positions and specific anomaly types.
"""

SYSTEM_CONTEXT = """You analyze a global line chart whose x-axis uses original series indices. When local evidence is needed, call inspect(anomaly,start,end), where anomaly is a stable candidate identifier and start/end are inclusive original indices. A continuation may contain calls for several unresolved candidates or one terminal answer, never both. Return the terminal answer only after no candidate remains unresolved."""

INSPECT_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect",
        "description": "Rerender an inclusive interval from the original numerical series.",
        "parameters": {
            "type": "object",
            "properties": {
                "anomaly": {"type": "integer"},
                "start": {"type": "integer"},
                "end": {"type": "integer"},
            },
            "required": ["anomaly", "start", "end"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class CandidatePlan:
    candidate_id: int
    proposal: Prediction
    truth: Prediction | None
    accepted_depth: int
    false_candidate: bool = False


def task_text(series: SyntheticSeries) -> str:
    shared = TASK_TEMPLATE.format(
        sequence_length=len(series.values),
        sampling_interval_seconds=series.sampling_interval_seconds,
    )
    vision_task = shared.replace(
        "<ts><ts/>",
        "the global line chart above (the horizontal axis uses original indices)",
    )
    return append_output_format_guide(vision_task)


def _initial_messages(series: SyntheticSeries) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_CONTEXT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": task_text(series)},
            ],
        },
    ]


def _reasoning(text: str) -> str:
    return f"<think>{text}</think>"


def _answer(series: SyntheticSeries) -> str:
    templates = (
        "I will serialize the finalized candidates in ascending original-index order.",
        "The candidate states are resolved; I will now emit only the ordered terminal list.",
        "I will convert the final interval records to the required inclusive-index answer.",
    )
    selector = sum(ord(char) for char in series.sample_id) % len(templates)
    return _reasoning(templates[selector]) + "\n" + format_answer(series.anomalies)


def _source_metadata(series: SyntheticSeries) -> dict[str, Any]:
    return {
        "sampling_interval_seconds": series.sampling_interval_seconds,
        "source_factors": series.factors,
    }


def _rng(series: SyntheticSeries) -> np.random.Generator:
    identifier = sum((index + 1) * ord(char) for index, char in enumerate(series.sample_id))
    return np.random.default_rng(identifier + 31 * len(series.values))


def _perturb(proposal: Prediction, length: int, rng: np.random.Generator) -> Prediction:
    duration = proposal.end - proposal.start + 1
    shift = int(round(rng.uniform(-0.04, 0.04) * length))
    scale = float(rng.uniform(0.85, 1.20))
    width = max(1, int(round(duration * scale)))
    center = int(round((proposal.start + proposal.end) / 2.0)) + shift
    start = max(0, min(length - width, center - width // 2))
    end = min(length - 1, start + width - 1)
    return Prediction(start, end, proposal.pattern, proposal.amplitude)


def _candidate_plans(series: SyntheticSeries) -> list[CandidatePlan]:
    rng = _rng(series)
    plans = []
    for candidate_id, anomaly in enumerate(series.anomalies):
        depth = int(rng.choice((1, 2, 3), p=(0.70, 0.22, 0.08)))
        plans.append(
            CandidatePlan(
                candidate_id,
                _perturb(anomaly, len(series.values), rng),
                anomaly,
                depth,
            )
        )
    if series.anomalies and rng.random() < 0.05:
        width = max(2, int(round(0.05 * len(series.values))))
        start = int(rng.integers(0, max(1, len(series.values) - width)))
        false = Prediction(start, start + width - 1, "candidate", 0.0)
        plans.append(CandidatePlan(len(plans), false, None, 1, True))
    return plans


def _estimate(plan: CandidatePlan, round_index: int) -> Prediction:
    if plan.truth is None:
        return plan.proposal
    fraction = min(1.0, (round_index + 1) / plan.accepted_depth)
    start = int(round((1.0 - fraction) * plan.proposal.start + fraction * plan.truth.start))
    end = int(round((1.0 - fraction) * plan.proposal.end + fraction * plan.truth.end))
    return Prediction(start, max(start, end), plan.truth.pattern, plan.truth.amplitude)


def _window(plan: CandidatePlan, round_index: int, length: int, rng: np.random.Generator) -> InspectRequest:
    estimate = _estimate(plan, round_index)
    event_width = estimate.end - estimate.start + 1
    if round_index == 0:
        width = max(int(math.ceil(0.20 * length)), int(math.ceil(1.20 * event_width)), 2)
        center = (estimate.start + estimate.end) // 2
        if plan.accepted_depth > 1:
            direction = -1 if rng.random() < 0.5 else 1
            center += direction * int(round(rng.uniform(0.03, 0.12) * length))
    else:
        previous = _estimate(plan, round_index - 1)
        if interval_iou(previous, estimate) >= 0.3:
            padding = max(2, int(math.ceil(event_width * (0.45 / (round_index + 1)))))
            width = min(length, event_width + 2 * padding)
        else:
            width = max(int(math.ceil(0.20 * length)), int(math.ceil(1.20 * event_width)))
        center = (estimate.start + estimate.end) // 2
    start = center - width // 2
    end = start + width - 1
    return InspectRequest(plan.candidate_id, start, end)


def _tool_call_text(requests: list[InspectRequest], variant: int) -> str:
    calls = []
    for request in requests:
        payload = {
            "name": "inspect",
            "arguments": {
                "anomaly": request.anomaly,
                "start": request.start,
                "end": request.end,
            },
        }
        calls.append("<tool_call>" + json.dumps(payload, separators=(",", ":")) + "</tool_call>")
    templates = (
        "The unresolved candidates require synchronized local evidence before revision.",
        "I will inspect every active candidate in this round and revise them jointly.",
        "The current candidate records need aligned local views before confirmation or removal.",
    )
    return _reasoning(templates[variant % len(templates)]) + "\n" + "\n".join(calls)


def _tool_response(result: Any) -> str:
    return (
        f"candidate={result.anomaly}; requested=[{result.requested_start},{result.requested_end}]; "
        f"executed=[{result.executed_start},{result.executed_end}]; "
        f"local_value_range=[{result.value_min:g},{result.value_max:g}]; "
        "coordinates are inclusive original indices."
    )


def build_stage1_record(series: SyntheticSeries, image_path: str) -> dict[str, Any]:
    """Stage 1 maps one global chart directly to the terminal continuation."""

    return {
        **_source_metadata(series),
        "source_values": list(series.values),
        "sample_id": series.sample_id,
        "messages": _initial_messages(series),
        "images": [image_path],
        "image_manifest": [{"kind": "global", "image": image_path}],
        "target_kind": "answer",
        "target": _answer(series),
        "sequence_length": len(series.values),
    }


def build_warmup_records(
    series: SyntheticSeries,
    global_image_path: str,
    image_dir: str | Path,
    relative_image_dir: str,
    *,
    inspect_target_round: int | None = None,
) -> list[dict[str, Any]]:
    """Create continuation-level prefixes with same-round Multi-Candidate calls."""

    plans = _candidate_plans(series)
    if not plans:
        return [build_stage1_record(series, global_image_path)]
    rng = _rng(series)
    executor = InspectExecutor(series.values, image_dir)
    messages = _initial_messages(series)
    images = [global_image_path]
    image_manifest = [{"kind": "global", "image": global_image_path}]
    rows: list[dict[str, Any]] = []
    max_depth = max(plan.accepted_depth for plan in plans)
    target_round = (
        min(max(0, inspect_target_round), max_depth - 1)
        if inspect_target_round is not None
        else None
    )
    for round_index in range(max_depth):
        active = [plan for plan in plans if plan.accepted_depth > round_index]
        requests = [_window(plan, round_index, len(series.values), rng) for plan in active]
        target = _tool_call_text(requests, round_index + len(series.sample_id))
        rows.append(
            {
                **_source_metadata(series),
                "source_values": list(series.values),
                "sample_id": f"{series.sample_id}-round-{round_index + 1}",
                "messages": [dict(message) for message in messages],
                "images": list(images),
                "image_manifest": list(image_manifest),
                "tools": [INSPECT_TOOL],
                "target_kind": "inspect",
                "target": target,
                "sequence_length": len(series.values),
            }
        )
        if target_round is not None and round_index == target_round:
            return rows
        results = executor.execute_batch(requests)
        if any(not result.accepted or result.image_path is None for result in results):
            raise RuntimeError("synthetic warm-up request was unexpectedly rejected")
        messages.append({"role": "assistant", "content": target})
        for result in results:
            local_name = Path(result.image_path).name
            images.append(f"{relative_image_dir}/{local_name}")
            image_manifest.append(
                {
                    "kind": "local",
                    "image": f"{relative_image_dir}/{local_name}",
                    "candidate_id": result.anomaly,
                    "requested": [result.requested_start, result.requested_end],
                    "executed": [result.executed_start, result.executed_end],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "name": "inspect",
                    "content": [
                        {"type": "text", "text": _tool_response(result)},
                        {"type": "image"},
                    ],
                }
            )
    rows.append(
        {
            **_source_metadata(series),
            "source_values": list(series.values),
            "sample_id": series.sample_id + "-terminal",
            "messages": messages,
            "images": images,
            "image_manifest": image_manifest,
            "tools": [INSPECT_TOOL],
            "target_kind": "answer",
            "target": _answer(series),
            "sequence_length": len(series.values),
        }
    )
    return rows


def build_grpo_record(series: SyntheticSeries, image_path: str) -> dict[str, Any]:
    """Build a label-private initial turn for on-policy Stage-2 GRPO."""

    plans = _candidate_plans(series)
    return {
        **_source_metadata(series),
        "sample_id": series.sample_id,
        "prompt": _initial_messages(series),
        "tools": [INSPECT_TOOL],
        "image": image_path,
        "image_manifest": [{"kind": "global", "image": image_path}],
        "private_values": list(series.values),
        "sequence_length": len(series.values),
        "solution": _answer(series),
        "expected_inspections": sum(plan.accepted_depth for plan in plans),
    }


def build_evaluation_record(series: SyntheticSeries, image_path: str) -> dict[str, Any]:
    return {
        **_source_metadata(series),
        "sample_id": series.sample_id,
        "prompt": _initial_messages(series),
        "tools": [INSPECT_TOOL],
        "image": image_path,
        "image_manifest": [{"kind": "global", "image": image_path}],
        "private_values": list(series.values),
        "sequence_length": len(series.values),
        "truth": [item.to_dict() for item in series.anomalies],
    }


def render_global_for_record(series: SyntheticSeries, path: str | Path) -> Path:
    return render_global(series.values, path)
