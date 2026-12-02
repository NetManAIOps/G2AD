#!/usr/bin/env python3
"""Generate text-free PDF illustrations for the active training patterns."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data/anomaly_patterns/figures"
SEED = 43
N_POINTS = 96
EVENT_START = 36
EVENT_END = 60
LINE_COLOR = "#222222"
PDF_METADATA = {"CreationDate": None, "ModDate": None}

PATTERNS = (
    "spike",
    "dip",
    "multi_spike",
    "multi_dip",
    "sudden_increase",
    "sudden_decrease",
    "periodic_pattern_break_by_point",
    "periodic_pattern_break_by_sequence",
    "periodic_pattern_break_by_frequency",
    "zero_values",
)


def gaussian_pulse(index: np.ndarray, center: float, width: float) -> np.ndarray:
    """Return a unit-height Gaussian pulse."""

    return np.exp(-0.5 * ((index - center) / width) ** 2)


def normal_series(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create a low-noise periodic baseline shared by all illustrations."""

    index = np.arange(N_POINTS, dtype=float)
    values = (
        0.55
        + 0.075 * np.sin(2.0 * np.pi * index / 24.0)
        + 0.025 * np.sin(2.0 * np.pi * index / 9.0 + 0.65)
        + rng.normal(0.0, 0.012, N_POINTS)
    )
    return index, values


def periodic_series(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create a clean periodic baseline for periodic-break illustrations."""

    index = np.arange(N_POINTS, dtype=float)
    values = (
        0.55
        + 0.12 * np.sin(2.0 * np.pi * index / 18.0 + 0.35)
        + rng.normal(0.0, 0.002, N_POINTS)
    )
    return index, values


def build_patterns() -> dict[str, np.ndarray]:
    """Construct one deterministic conceptual example per training label."""

    rng = np.random.default_rng(SEED)
    index, baseline = normal_series(rng)
    periodic_rng = np.random.default_rng(SEED + 1)
    _, periodic_baseline = periodic_series(periodic_rng)
    start, end = EVENT_START, EVENT_END
    center = (start + end) / 2
    patterns: dict[str, np.ndarray] = {}

    values = baseline.copy()
    values += 0.52 * gaussian_pulse(index, center, 1.7)
    patterns["spike"] = values

    values = baseline.copy()
    values -= 0.47 * gaussian_pulse(index, center, 1.9)
    patterns["dip"] = values

    values = baseline.copy()
    for pulse_center, scale in ((39, 0.35), (45, 0.48), (52, 0.40), (59, 0.52)):
        values += scale * gaussian_pulse(index, pulse_center, 1.15)
    patterns["multi_spike"] = values

    values = baseline.copy()
    for pulse_center, scale in ((39, 0.32), (45, 0.45), (52, 0.38), (59, 0.48)):
        values -= scale * gaussian_pulse(index, pulse_center, 1.25)
    patterns["multi_dip"] = values

    values = baseline.copy()
    values[start : end + 1] += 0.38
    patterns["sudden_increase"] = values

    values = baseline.copy()
    values[start : end + 1] -= 0.38
    patterns["sudden_decrease"] = values

    values = periodic_baseline.copy()
    values[int(center)] += 0.06
    patterns["periodic_pattern_break_by_point"] = values

    values = periodic_baseline.copy()
    local_length = end - start + 1
    local_index = np.arange(local_length, dtype=float)
    reference = periodic_baseline[start : end + 1]
    shifted = (
        0.55
        + 0.06
        * np.sin(2.0 * np.pi * (start + local_index) / 18.0 + 0.95)
        + periodic_rng.normal(0.0, 0.002, local_length)
    )
    blend = 0.80 * np.sin(np.pi * np.linspace(0.0, 1.0, local_length)) ** 2
    values[start : end + 1] = reference + blend * (shifted - reference)
    patterns["periodic_pattern_break_by_sequence"] = values

    values = periodic_baseline.copy()
    frequency_start, frequency_end = 30, 66
    frequency_length = frequency_end - frequency_start + 1
    frequency_index = np.arange(frequency_length, dtype=float)
    periodic_index = np.arange(N_POINTS, dtype=float)
    clean_periodic_baseline = (
        0.55 + 0.12 * np.sin(2.0 * np.pi * periodic_index / 18.0 + 0.35)
    )
    unchanged_noise = (
        periodic_baseline - clean_periodic_baseline
    )[frequency_start : frequency_end + 1]
    start_phase = 2.0 * np.pi * frequency_start / 18.0 + 0.35
    faster = (
        0.55
        + 0.12 * np.sin(start_phase + 2.0 * np.pi * frequency_index / 6.0)
        + unchanged_noise
    )
    values[frequency_start : frequency_end + 1] = faster
    patterns["periodic_pattern_break_by_frequency"] = values

    # Keep the generic-example random stream stable after separating the
    # periodic panels, so the zero-values illustration remains unchanged.
    rng.normal(0.0, 0.010, local_length)
    rng.normal(0.0, 0.010, local_length)
    values = baseline.copy()
    values[start : end + 1] = rng.normal(0.012, 0.004, local_length)
    patterns["zero_values"] = values

    return patterns


def save_pdf(order: int, pattern: str, values: np.ndarray, output_dir: Path) -> Path:
    """Export a transparent, frameless 3:1 vector panel."""

    index = np.arange(len(values))
    figure = plt.figure(figsize=(3.0, 1.0), dpi=300)
    figure.patch.set_alpha(0.0)
    axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axis.patch.set_alpha(0.0)
    axis.plot(
        index,
        values,
        color=LINE_COLOR,
        linewidth=1.55,
        solid_capstyle="round",
        solid_joinstyle="round",
        antialiased=True,
    )
    axis.set_xlim(0, len(values) - 1)
    value_range = float(values.max() - values.min())
    margin = max(0.015, 0.08 * value_range)
    axis.set_ylim(float(values.min()) - margin, float(values.max()) + margin)
    axis.set_axis_off()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{order:02d}_{pattern}.pdf"
    figure.savefig(
        output_path,
        format="pdf",
        transparent=True,
        pad_inches=0,
        metadata=PDF_METADATA,
    )
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    patterns = build_patterns()
    for order, pattern in enumerate(PATTERNS, start=1):
        print(save_pdf(order, pattern, patterns[pattern], args.output.resolve()))


if __name__ == "__main__":
    main()
