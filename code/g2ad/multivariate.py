"""Aligned rendering and channel-selective inspection for multivariate series."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class MultivariateInspectResult:
    status: str
    anomaly: int
    requested_start: int
    requested_end: int
    executed_start: int | None = None
    executed_end: int | None = None
    channels: tuple[int, ...] = ()
    image_path: str | None = None
    message: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status in {"ok", "clipped"}

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["accepted"] = self.accepted
        return value


def _matrix(values: Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError("multivariate values must have shape [time, channels]")
    if not np.all(np.isfinite(array)):
        raise ValueError("multivariate values cannot contain NaN or Inf")
    return array


def render_multichannel(
    values: Sequence[Sequence[float]],
    output_path: str | Path,
    *,
    start: int = 0,
    end: int | None = None,
    channels: Sequence[int] | None = None,
) -> Path:
    """Draw aligned 4:1 channel panels with shared x and independent y scales."""

    matrix = _matrix(values)
    final = matrix.shape[0] - 1 if end is None else end
    if start < 0 or final < start or final >= matrix.shape[0]:
        raise ValueError("render bounds must be valid inclusive indices")
    selected = tuple(range(matrix.shape[1])) if channels is None else tuple(channels)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("channels must be a non-empty unique sequence")
    if any(not isinstance(channel, int) or channel < 0 or channel >= matrix.shape[1] for channel in selected):
        raise ValueError("channel index is outside the multivariate series")

    x = np.arange(start, final + 1)
    figure, axes = plt.subplots(
        len(selected),
        1,
        figsize=(8.0, 2.0 * len(selected)),
        dpi=128,
        sharex=True,
        squeeze=False,
    )
    for row, channel in enumerate(selected):
        axis = axes[row, 0]
        y = matrix[start : final + 1, channel]
        axis.plot(x, y, color="#2468A2", linewidth=1.15)
        low, high = float(np.min(y)), float(np.max(y))
        padding = max((high - low) * 0.06, max(abs(low), abs(high), 1.0) * 1e-3)
        axis.set_ylim(low - padding, high + padding)
        axis.set_ylabel(f"Ch. {channel + 1}", fontsize=8)
        axis.grid(color="#E3E8EE", linewidth=0.45)
        axis.tick_params(labelsize=7)
    axes[-1, 0].set_xlim(start, final)
    axes[-1, 0].ticklabel_format(axis="x", style="plain", useOffset=False)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(pad=0.5, h_pad=0.35)
    figure.savefig(
        path,
        dpi=128,
        facecolor="white",
        metadata={"Software": "G2AD"},
    )
    plt.close(figure)
    return path


def render_multichannel_groups(
    values: Sequence[Sequence[float]],
    output_dir: str | Path,
    *,
    group_size: int,
    start: int = 0,
    end: int | None = None,
) -> list[Path]:
    """Split many channels into ordered groups covering the same time range."""

    matrix = _matrix(values)
    if group_size < 1:
        raise ValueError("group_size must be positive")
    destination = Path(output_dir)
    paths = []
    for first in range(0, matrix.shape[1], group_size):
        channels = tuple(range(first, min(matrix.shape[1], first + group_size)))
        paths.append(
            render_multichannel(
                matrix,
                destination / f"channels_{channels[0]:03d}_{channels[-1]:03d}.png",
                start=start,
                end=end,
                channels=channels,
            )
        )
    return paths


class MultivariateInspectExecutor:
    """Validate a time/channel request and redraw synchronized local panels."""

    def __init__(self, values: Sequence[Sequence[float]], output_dir: str | Path):
        self.values = _matrix(values)
        self.output_dir = Path(output_dir)
        self._count = 0

    def execute(
        self,
        anomaly: int,
        start: int,
        end: int,
        channels: Sequence[int] | None = None,
    ) -> MultivariateInspectResult:
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (anomaly, start, end)):
            return MultivariateInspectResult("invalid_integer", -1, 0, 0, message="integer fields required")
        if anomaly < 0 or start > end:
            return MultivariateInspectResult("invalid_request", anomaly, start, end)
        if end < 0 or start >= self.values.shape[0]:
            return MultivariateInspectResult("fully_outside", anomaly, start, end)
        executed_start = max(0, start)
        executed_end = min(self.values.shape[0] - 1, end)
        if executed_end - executed_start + 1 < 2:
            return MultivariateInspectResult("slice_too_short", anomaly, start, end)
        selected = tuple(range(self.values.shape[1])) if channels is None else tuple(channels)
        if not selected or len(set(selected)) != len(selected) or any(
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or channel < 0
            or channel >= self.values.shape[1]
            for channel in selected
        ):
            return MultivariateInspectResult("invalid_channels", anomaly, start, end)
        self._count += 1
        path = render_multichannel(
            self.values,
            self.output_dir / f"inspect_{self._count:04d}_candidate_{anomaly}.png",
            start=executed_start,
            end=executed_end,
            channels=selected,
        )
        status = "clipped" if (start, end) != (executed_start, executed_end) else "ok"
        return MultivariateInspectResult(
            status,
            anomaly,
            start,
            end,
            executed_start,
            executed_end,
            selected,
            str(path),
        )
