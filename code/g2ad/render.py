"""Deterministic line-chart rendering for global and local views."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class RenderSpec:
    width: int
    height: int
    x_major_ticks: int
    x_minor_ticks: int
    y_major_ticks: int
    y_minor_ticks: int
    dpi: int = 128


GLOBAL_RENDER_SPEC = RenderSpec(
    width=2048,
    height=512,
    x_major_ticks=21,
    x_minor_ticks=20,
    y_major_ticks=13,
    y_minor_ticks=12,
)

LOCAL_RENDER_SPEC = RenderSpec(
    width=1024,
    height=256,
    x_major_ticks=11,
    x_minor_ticks=10,
    y_major_ticks=7,
    y_minor_ticks=6,
)


def extrema_preserving_envelope(
    indices: np.ndarray,
    values: np.ndarray,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a long series while preserving each bin's extrema in time order."""

    if len(values) <= max_points:
        return indices, values
    if max_points < 2:
        raise ValueError("max_points must be at least two.")
    if max_points == 2:
        return indices[[0, -1]], values[[0, -1]]
    if max_points == 3:
        extreme = int(np.argmax(np.abs(values - np.median(values))))
        positions = sorted({0, extreme, len(values) - 1})
        return indices[positions], values[positions]

    selected_positions = {0, len(values) - 1}
    bin_count = max(1, (max_points - 2) // 2)
    for positions in np.array_split(np.arange(len(values)), bin_count):
        if positions.size == 0:
            continue
        local_values = values[positions]
        selected_positions.add(int(positions[int(np.argmin(local_values))]))
        selected_positions.add(int(positions[int(np.argmax(local_values))]))
    ordered_positions = sorted(selected_positions)
    output_indices = [int(indices[position]) for position in ordered_positions]
    output_values = [float(values[position]) for position in ordered_positions]
    return np.asarray(output_indices), np.asarray(output_values)


def _finite_values(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError("A rendered series must contain at least two points.")
    if not np.all(np.isfinite(array)):
        raise ValueError("A rendered series cannot contain NaN or Inf.")
    return array


def _ticks(low: float, high: float, count: int) -> np.ndarray:
    if count <= 1 or low == high:
        return np.asarray([low])
    return np.linspace(low, high, count)


def _integer_ticks(low: int, high: int, count: int) -> np.ndarray:
    if count <= 1 or low == high:
        return np.asarray([low], dtype=np.int64)
    return np.unique(np.rint(np.linspace(low, high, count)).astype(np.int64))


def render_line_chart(
    indices: Sequence[int] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    output_path: str | Path,
    spec: RenderSpec,
    *,
    reduce_long_series: bool,
) -> Path:
    """Render values against their original integer indices without annotations."""

    y = _finite_values(values)
    x = np.asarray(indices, dtype=np.int64)
    if x.ndim != 1 or len(x) != len(y):
        raise ValueError("indices and values must be one-dimensional and equally sized.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("indices must be strictly increasing.")

    plot_x, plot_y = x, y
    if reduce_long_series:
        plot_x, plot_y = extrema_preserving_envelope(x, y, max_points=spec.width)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(spec.width / spec.dpi, spec.height / spec.dpi), dpi=spec.dpi)
    figure.patch.set_facecolor("white")
    axis.set_facecolor("white")
    axis.plot(plot_x, plot_y, color="#2468A2", linewidth=1.35, antialiased=True)
    axis.set_xlim(float(x[0]), float(x[-1]))

    y_min, y_max = float(np.min(y)), float(np.max(y))
    padding = max((y_max - y_min) * 0.06, max(abs(y_min), abs(y_max), 1.0) * 1e-3)
    axis.set_ylim(y_min - padding, y_max + padding)
    axis.set_xticks(_integer_ticks(int(x[0]), int(x[-1]), spec.x_major_ticks))
    axis.set_xticks(_integer_ticks(int(x[0]), int(x[-1]), spec.x_minor_ticks), minor=True)
    axis.set_yticks(_ticks(y_min - padding, y_max + padding, spec.y_major_ticks))
    axis.set_yticks(_ticks(y_min - padding, y_max + padding, spec.y_minor_ticks), minor=True)
    axis.grid(which="major", color="#D7DEE7", linewidth=0.55, alpha=0.75)
    axis.grid(which="minor", color="#EEF1F5", linewidth=0.35, alpha=0.65)
    axis.tick_params(axis="both", which="major", labelsize=8, colors="#28323C")
    axis.tick_params(axis="both", which="minor", length=2)
    axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    for spine in axis.spines.values():
        spine.set_color("#8B98A5")
        spine.set_linewidth(0.6)

    figure.subplots_adjust(left=0.055, right=0.995, bottom=0.18, top=0.98)
    figure.savefig(
        path,
        dpi=spec.dpi,
        facecolor="white",
        metadata={"Software": "G2AD"},
    )
    plt.close(figure)
    return path


def render_global(values: Sequence[float], output_path: str | Path) -> Path:
    """Render a full series with the paper's global-view dimensions."""

    indices = np.arange(len(values), dtype=np.int64)
    return render_line_chart(
        indices,
        values,
        output_path,
        GLOBAL_RENDER_SPEC,
        reduce_long_series=True,
    )


def render_local(
    values: Sequence[float],
    start: int,
    end: int,
    output_path: str | Path,
) -> Path:
    """Rerender an inclusive numerical slice using original x-axis indices."""

    if start < 0 or end < start or end >= len(values):
        raise ValueError("Local render bounds must be valid inclusive series indices.")
    indices = np.arange(start, end + 1, dtype=np.int64)
    return render_line_chart(
        indices,
        values[start : end + 1],
        output_path,
        LOCAL_RENDER_SPEC,
        reduce_long_series=False,
    )
