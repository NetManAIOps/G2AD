"""Label-private online `inspect` environment for multimodal GRPO rollouts."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from threading import Lock
from typing import Any

from PIL import Image

from .inspect import InspectExecutor, InspectResult


class InspectEnvironment:
    """Expose one tool while retaining raw values as model-private state."""

    def __init__(
        self,
        artifact_root: str | Path,
        max_accepted_inspections_per_candidate: int = 3,
    ):
        self.artifact_root = Path(artifact_root)
        if max_accepted_inspections_per_candidate < 1:
            raise ValueError("candidate inspection allowance must be positive")
        self.max_accepted_inspections_per_candidate = max_accepted_inspections_per_candidate
        self.accepted_by_candidate: dict[int, int] = {}
        self._inflight_by_candidate: dict[int, int] = {}
        self.attempt_count = 0
        self._state_lock = Lock()
        self._executor: InspectExecutor | None = None
        self._sample_id = "uninitialized"

    @property
    def inspection_count(self) -> int:
        """Total accepted local views, used by the inspection-count reward."""

        return sum(self.accepted_by_candidate.values())

    def reset(self, **example: Any) -> None:
        values = example.get("private_values")
        if not isinstance(values, (list, tuple)):
            raise ValueError("GRPO rows require private_values")
        raw_sample_id = str(example.get("sample_id", "sample"))
        self._sample_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_sample_id).strip("._") or "sample"
        self.accepted_by_candidate = {}
        self._inflight_by_candidate = {}
        self.attempt_count = 0
        output = self.artifact_root / self._sample_id
        self._executor = InspectExecutor(values, output)
        return None

    async def inspect(self, anomaly: int, start: int, end: int) -> list[dict[str, Any]]:
        """Render an inclusive original-index interval for one candidate.

        Args:
            anomaly: Stable non-negative candidate identifier.
            start: Inclusive start index in the original full series.
            end: Inclusive end index in the original full series.

        Returns:
            Text and a rerendered local chart, or a recoverable error message.
        """

        if self._executor is None:
            raise RuntimeError("environment must be reset before use")
        result = await asyncio.to_thread(
            self._execute_payload,
            {"anomaly": anomaly, "start": start, "end": end},
        )
        return self._response(result)

    def _inspect_many(self, requests: list[dict[str, int]]) -> list[list[dict[str, Any]]]:
        """Handle all calls from one continuation before the next generation."""

        with ThreadPoolExecutor(max_workers=max(1, len(requests))) as pool:
            results = list(pool.map(self._execute_payload, requests))
        return [self._response(result) for result in results]

    def _execute_payload(self, payload: dict[str, int]) -> InspectResult:
        if self._executor is None:
            raise RuntimeError("environment must be reset before use")
        anomaly = payload.get("anomaly")
        candidate = anomaly if isinstance(anomaly, int) and not isinstance(anomaly, bool) else None
        reserved = False
        with self._state_lock:
            self.attempt_count += 1
            if candidate is not None:
                used = self.accepted_by_candidate.get(candidate, 0)
                inflight = self._inflight_by_candidate.get(candidate, 0)
                if used + inflight >= self.max_accepted_inspections_per_candidate:
                    return InspectResult(
                        status="candidate_depth_exhausted",
                        anomaly=candidate,
                        requested_start=payload.get("start"),
                        requested_end=payload.get("end"),
                        message="This candidate has reached its accepted-inspection allowance.",
                    )
                self._inflight_by_candidate[candidate] = inflight + 1
                reserved = True
        try:
            result = self._executor.execute_payload(payload)
        finally:
            if reserved and candidate is not None:
                with self._state_lock:
                    self._inflight_by_candidate[candidate] -= 1
        if result.accepted and result.anomaly is not None:
            with self._state_lock:
                self.accepted_by_candidate[result.anomaly] = (
                    self.accepted_by_candidate.get(result.anomaly, 0) + 1
                )
        return result

    @staticmethod
    def _response(result: InspectResult) -> list[dict[str, Any]]:
        if not result.accepted or result.image_path is None:
            detail = f": {result.message}" if result.message else ""
            return [{"type": "text", "text": f"recoverable_inspect_error: {result.status}{detail}"}]
        with Image.open(result.image_path) as image:
            chart = image.convert("RGB").copy()
        return [
            {
                "type": "text",
                "text": (
                    f"candidate={result.anomaly}; requested=[{result.requested_start},"
                    f"{result.requested_end}]; executed=[{result.executed_start},"
                    f"{result.executed_end}]; local_value_range=[{result.value_min:g},"
                    f"{result.value_max:g}]; coordinates are inclusive original indices."
                ),
            },
            {"type": "image", "image": chart},
        ]


def make_environment_factory(
    artifact_root: str | Path,
    max_accepted_inspections_per_candidate: int = 3,
):
    def factory() -> InspectEnvironment:
        return InspectEnvironment(
            artifact_root,
            max_accepted_inspections_per_candidate=max_accepted_inspections_per_candidate,
        )

    return factory
