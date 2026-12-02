"""Core objects and execution logic for candidate-bound inspection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Sequence

import numpy as np

from .render import render_local


def is_strict_integer(value: object) -> bool:
    """Return whether a value is an integer but not a Boolean."""

    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Prediction:
    """One anomaly prediction in the original inclusive coordinate system."""

    start: int
    end: int
    pattern: str
    amplitude: float

    def __post_init__(self) -> None:
        if not is_strict_integer(self.start) or not is_strict_integer(self.end):
            raise ValueError("Prediction bounds must be integers.")
        if self.start < 0 or self.end < self.start:
            raise ValueError("Prediction bounds must form a non-negative inclusive interval.")
        if not isinstance(self.pattern, str) or not self.pattern.strip():
            raise ValueError("Prediction pattern must be a non-empty string.")
        if isinstance(self.amplitude, bool) or not isinstance(self.amplitude, (int, float)):
            raise ValueError("Prediction amplitude must be numeric.")
        if not isfinite(float(self.amplitude)) or float(self.amplitude) < 0:
            raise ValueError("Prediction amplitude must be finite and non-negative.")

    def as_tuple(self) -> tuple[int, int, str, float]:
        return self.start, self.end, self.pattern, float(self.amplitude)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "pattern": self.pattern,
            "amplitude": float(self.amplitude),
        }


@dataclass(frozen=True)
class InspectRequest:
    """A model-issued request for one candidate-specific local view."""

    anomaly: int
    start: int
    end: int

    def __post_init__(self) -> None:
        for name, value in (("anomaly", self.anomaly), ("start", self.start), ("end", self.end)):
            if not is_strict_integer(value):
                raise ValueError(f"{name} must be an integer.")
        if self.anomaly < 0:
            raise ValueError("anomaly must be non-negative.")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "InspectRequest":
        if set(payload) != {"anomaly", "start", "end"}:
            raise ValueError("inspect requires exactly anomaly, start, and end.")
        return cls(
            anomaly=payload["anomaly"],  # type: ignore[arg-type]
            start=payload["start"],  # type: ignore[arg-type]
            end=payload["end"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class InspectResult:
    """Executor response without labels or model-side candidate decisions."""

    status: str
    anomaly: int | None
    requested_start: int | None
    requested_end: int | None
    executed_start: int | None = None
    executed_end: int | None = None
    point_count: int = 0
    value_min: float | None = None
    value_max: float | None = None
    image_path: str | None = None
    message: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status in {"ok", "clipped"}

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["accepted"] = self.accepted
        return payload


class InspectExecutor:
    """Validate, clip, and rerender local numerical views without label access."""

    def __init__(self, values: Sequence[float], output_dir: str | Path, minimum_points: int = 2):
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.ndim != 1 or len(self.values) < minimum_points:
            raise ValueError("values must be a one-dimensional series with enough points.")
        if not np.all(np.isfinite(self.values)):
            raise ValueError("values cannot contain NaN or Inf.")
        if minimum_points < 2:
            raise ValueError("minimum_points must be at least two.")
        self.output_dir = Path(output_dir)
        self.minimum_points = minimum_points
        self._render_count = 0
        self._render_lock = Lock()

    def execute_payload(self, payload: Mapping[str, object]) -> InspectResult:
        """Execute an untrusted call payload and return a typed failure when needed."""

        anomaly = payload.get("anomaly")
        start = payload.get("start")
        end = payload.get("end")
        if set(payload) != {"anomaly", "start", "end"} or not all(
            is_strict_integer(value) for value in (anomaly, start, end)
        ):
            return InspectResult(
                status="invalid_integer",
                anomaly=anomaly if is_strict_integer(anomaly) else None,
                requested_start=start if is_strict_integer(start) else None,
                requested_end=end if is_strict_integer(end) else None,
                message="inspect requires exactly three integer arguments.",
            )
        if int(anomaly) < 0:
            return InspectResult(
                status="negative_anomaly",
                anomaly=int(anomaly),
                requested_start=int(start),
                requested_end=int(end),
                message="anomaly must be non-negative.",
            )
        return self.execute(InspectRequest(int(anomaly), int(start), int(end)))

    def execute(self, request: InspectRequest) -> InspectResult:
        """Execute one request using inclusive original coordinates."""

        if request.start > request.end:
            return self._failure("reverse_interval", request, "start cannot exceed end.")
        last_index = len(self.values) - 1
        if request.end < 0 or request.start > last_index:
            return self._failure("fully_outside", request, "The interval does not overlap the series.")

        executed_start = max(0, request.start)
        executed_end = min(last_index, request.end)
        point_count = executed_end - executed_start + 1
        if point_count < self.minimum_points:
            return InspectResult(
                status="slice_too_short",
                anomaly=request.anomaly,
                requested_start=request.start,
                requested_end=request.end,
                executed_start=executed_start,
                executed_end=executed_end,
                point_count=point_count,
                message=f"A local view requires at least {self.minimum_points} points.",
            )

        with self._render_lock:
            self._render_count += 1
            render_index = self._render_count
        filename = (
            f"inspect_{render_index:04d}_candidate_"
            f"{request.anomaly}_{executed_start}_{executed_end}.png"
        )
        image_path = render_local(
            self.values,
            executed_start,
            executed_end,
            self.output_dir / filename,
        )
        local_values = self.values[executed_start : executed_end + 1]
        status = "clipped" if (executed_start, executed_end) != (request.start, request.end) else "ok"
        return InspectResult(
            status=status,
            anomaly=request.anomaly,
            requested_start=request.start,
            requested_end=request.end,
            executed_start=executed_start,
            executed_end=executed_end,
            point_count=point_count,
            value_min=float(np.min(local_values)),
            value_max=float(np.max(local_values)),
            image_path=str(image_path),
        )

    def execute_batch(self, requests: Sequence[InspectRequest]) -> list[InspectResult]:
        """Execute same-generation requests concurrently and preserve order."""

        if not requests:
            return []
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            return list(pool.map(self.execute, requests))

    @staticmethod
    def _failure(status: str, request: InspectRequest, message: str) -> InspectResult:
        return InspectResult(
            status=status,
            anomaly=request.anomaly,
            requested_start=request.start,
            requested_end=request.end,
            message=message,
        )


def interval_iou(left: Prediction, right: Prediction) -> float:
    """Compute IoU for two inclusive integer intervals."""

    intersection = max(0, min(left.end, right.end) - max(left.start, right.start) + 1)
    if intersection == 0:
        return 0.0
    union = (left.end - left.start + 1) + (right.end - right.start + 1) - intersection
    return intersection / union


@dataclass
class CandidateState:
    candidate_id: int
    proposal: Prediction
    status: str = "active"
    accepted_inspections: int = 0
    revisions: list[Prediction] = field(default_factory=list)


class CandidateController:
    """Track independent candidates while keeping the executor decision-free."""

    def __init__(self, iou_threshold: float = 0.9, max_accepted_inspections: int = 3):
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must lie in [0, 1].")
        if max_accepted_inspections < 1:
            raise ValueError("max_accepted_inspections must be positive.")
        self.iou_threshold = iou_threshold
        self.max_accepted_inspections = max_accepted_inspections
        self._states: dict[int, CandidateState] = {}

    def register(self, candidate_id: int, proposal: Prediction) -> None:
        if candidate_id < 0 or candidate_id in self._states:
            raise ValueError("candidate_id must be unique and non-negative.")
        self._states[candidate_id] = CandidateState(candidate_id, proposal)

    def state(self, candidate_id: int) -> CandidateState:
        try:
            return self._states[candidate_id]
        except KeyError as error:
            raise KeyError(f"Unknown candidate {candidate_id}.") from error

    def active_candidate_ids(self) -> list[int]:
        return sorted(
            candidate_id
            for candidate_id, state in self._states.items()
            if state.status == "active"
        )

    def validate_round(self, requests: Sequence[InspectRequest]) -> None:
        """Require exactly one same-generation request per unresolved candidate."""

        expected = self.active_candidate_ids()
        observed = [request.anomaly for request in requests]
        if len(observed) != len(set(observed)):
            raise ValueError("A Gaze round cannot request the same candidate twice.")
        if sorted(observed) != expected:
            raise ValueError("A Gaze round must request every unresolved candidate exactly once.")

    def apply_revision(
        self,
        candidate_id: int,
        inspect_result: InspectResult,
        revision: Prediction | None,
    ) -> str:
        """Update one candidate after a local view and return its status."""

        state = self.state(candidate_id)
        if state.status != "active":
            raise ValueError("Only active candidates can be revised.")
        if inspect_result.anomaly != candidate_id:
            raise ValueError("The executor result does not match the candidate identifier.")
        if not inspect_result.accepted:
            return state.status

        state.accepted_inspections += 1
        if revision is None:
            if state.accepted_inspections >= self.max_accepted_inspections:
                state.status = "dropped"
            return state.status

        state.revisions.append(revision)
        if interval_iou(state.proposal, revision) >= self.iou_threshold:
            state.proposal = revision
            state.status = "confirmed"
        elif state.accepted_inspections >= self.max_accepted_inspections:
            state.proposal = revision
            state.status = "dropped"
        else:
            state.proposal = revision
        return state.status

    def confirmed_predictions(self) -> list[Prediction]:
        predictions = [
            state.proposal
            for state in self._states.values()
            if state.status == "confirmed"
        ]
        return sorted(
            predictions,
            key=lambda item: (item.start, item.end, item.pattern, item.amplitude),
        )

    def can_terminate(self) -> bool:
        """Return whether no unresolved candidate remains."""

        return not self.active_candidate_ids()


class ActiveInspectionRuntime:
    """Join candidate state with concurrent execution for one inference series."""

    def __init__(
        self,
        values: Sequence[float],
        proposals: Mapping[int, Prediction],
        output_dir: str | Path,
        *,
        iou_threshold: float = 0.9,
        max_accepted_inspections: int = 3,
    ):
        self.executor = InspectExecutor(values, output_dir)
        self.controller = CandidateController(iou_threshold, max_accepted_inspections)
        for candidate_id, proposal in sorted(proposals.items()):
            self.controller.register(candidate_id, proposal)

    def inspect_round(self, requests: Sequence[InspectRequest]) -> list[InspectResult]:
        """Validate one request per unresolved candidate and return all local views."""

        self.controller.validate_round(requests)
        return self.executor.execute_batch(requests)

    def revise_round(
        self,
        results: Sequence[InspectResult],
        revisions: Mapping[int, Prediction | None],
        discovered: Mapping[int, Prediction] | None = None,
    ) -> None:
        """Apply joint revisions, then register candidates found in local evidence."""

        expected = self.controller.active_candidate_ids()
        observed = [result.anomaly for result in results]
        if sorted(observed) != expected or sorted(revisions) != expected:
            raise ValueError("results and revisions must align with the unresolved candidate order")
        for result in results:
            if result.anomaly is None:
                raise ValueError("an executor result lacks a candidate identifier")
            self.controller.apply_revision(result.anomaly, result, revisions[result.anomaly])
        for candidate_id, proposal in sorted((discovered or {}).items()):
            self.controller.register(candidate_id, proposal)

    def terminal_predictions(self) -> list[Prediction]:
        if not self.controller.can_terminate():
            raise RuntimeError("a terminal answer is invalid while candidates remain unresolved")
        return self.controller.confirmed_predictions()
