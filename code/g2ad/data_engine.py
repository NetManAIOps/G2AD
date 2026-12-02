"""Deterministic synthetic time-series construction for the training examples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .inspect import Prediction


ACTIVE_PATTERNS = (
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

# These are proposal weights before eligibility and non-overlap constraints.
PATTERN_SAMPLING_WEIGHTS = np.asarray(
    (0.15, 0.15, 0.10, 0.10, 0.12, 0.12, 0.05, 0.05, 0.04, 0.12),
    dtype=np.float64,
)
PATTERN_DURATION = {
    "spike": (1, 10),
    "dip": (1, 10),
    "multi_spike": (10, 50),
    "multi_dip": (10, 50),
    "sudden_increase": (10, 50),
    "sudden_decrease": (10, 50),
    "periodic_pattern_break_by_point": (1, 1),
    "periodic_pattern_break_by_sequence": (5, 50),
    "periodic_pattern_break_by_frequency": (5, 300),
    "zero_values": (1, 50),
}
LENGTH_POOL = (288, 400, 1152, 4320)
SAMPLING_INTERVAL_POOL = (60, 300, 345, 600, 864, 1200, 3600)
SEASONALITY = ("none", "sine", "square", "triangle")
SEASONALITY_WEIGHTS = (0.30, 0.50, 0.10, 0.10)
TREND_TYPES = ("decreasing", "increasing", "steady", "random")


@dataclass(frozen=True)
class BaseComponents:
    """Retained factors let an anomaly alter only its intended property."""

    center: np.ndarray
    seasonal: np.ndarray
    noise: np.ndarray
    period: float
    seasonal_amplitude: float
    phase: float
    seasonality: str
    trend: str
    noise_level: str
    sampling_interval_seconds: int
    value_min: float
    value_max: float
    category: str

    @property
    def values(self) -> np.ndarray:
        return np.clip(
            self.center + self.seasonal + self.noise,
            self.value_min,
            self.value_max,
        )

    @property
    def factors(self) -> dict[str, object]:
        return {
            "category": self.category,
            "value_range": [self.value_min, self.value_max],
            "trend": self.trend,
            "seasonality": self.seasonality,
            "period_points": self.period,
            "noise": self.noise_level,
            "sampling_interval_seconds": self.sampling_interval_seconds,
        }


@dataclass(frozen=True)
class SyntheticSeries:
    sample_id: str
    values: tuple[float, ...]
    anomalies: tuple[Prediction, ...]
    sampling_interval_seconds: int
    factors: dict[str, object]


def _triangle(cycles: np.ndarray) -> np.ndarray:
    return 2.0 * np.abs(2.0 * (cycles - np.floor(cycles + 0.5))) - 1.0


def _waveform(kind: str, phase: np.ndarray) -> np.ndarray:
    if kind == "sine":
        return np.sin(phase)
    if kind == "square":
        return np.where(np.sin(phase) >= 0.0, 1.0, -1.0)
    if kind == "triangle":
        return _triangle(phase / (2.0 * np.pi))
    return np.zeros_like(phase)


def _eligible_periods(length: int, sampling_interval_seconds: int) -> list[float]:
    periods = []
    for seconds in (3600, 86400):
        period = seconds / sampling_interval_seconds
        if period >= 4.0 and length / period > 2.0:
            periods.append(float(period))
    return periods


def generate_base_series(
    length: int,
    rng: np.random.Generator,
    *,
    sampling_interval_seconds: int = 300,
    require_periodic: bool = False,
    require_low_noise: bool = False,
) -> BaseComponents:
    """Compose a bounded signal from range, trend, seasonality, and noise factors."""

    if length < 64:
        raise ValueError("length must be at least 64")
    categories = (
        ("bounded", -1.0, 1.0),
        ("nonnegative", 0.0, 100.0),
        ("small_nonnegative", 0.0, 1.0),
        ("centered", -100.0, 100.0),
    )
    category, value_min, value_max = categories[int(rng.integers(len(categories)))]
    value_span = value_max - value_min
    midpoint = (value_min + value_max) / 2.0
    index = np.arange(length, dtype=np.float64)

    trend = str(rng.choice(TREND_TYPES))
    slope = float(rng.uniform(0.04, 0.18) * value_span / max(length - 1, 1))
    if trend == "decreasing":
        slope *= -1.0
    elif trend == "steady":
        slope = 0.0
    center = midpoint + float(rng.uniform(-0.12, 0.12) * value_span) + slope * index
    if trend == "random":
        center += np.cumsum(rng.normal(0.0, 0.0025 * value_span, length))

    eligible = _eligible_periods(length, sampling_interval_seconds)
    seasonality = str(rng.choice(SEASONALITY, p=SEASONALITY_WEIGHTS))
    if require_periodic:
        if not eligible:
            raise ValueError("requested periodic record cannot show more than two cycles")
        seasonality = str(rng.choice(SEASONALITY[1:], p=(5 / 7, 1 / 7, 1 / 7)))
    elif seasonality != "none" and not eligible:
        seasonality = "none"
    period = float(rng.choice(eligible)) if seasonality != "none" else 0.0
    amplitude = float(rng.uniform(0.08, 0.20) * value_span) if period else 0.0
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    seasonal_phase = 2.0 * np.pi * index / period + phase if period else np.zeros(length)
    seasonal = amplitude * _waveform(seasonality, seasonal_phase)

    noise_level = "low" if require_low_noise else str(rng.choice(("low", "noisy")))
    noise_scale = (0.006 if noise_level == "low" else 0.025) * value_span
    noise = rng.normal(0.0, noise_scale, length)
    return BaseComponents(
        center=center,
        seasonal=seasonal,
        noise=noise,
        period=period,
        seasonal_amplitude=amplitude,
        phase=phase,
        seasonality=seasonality,
        trend=trend,
        noise_level=noise_level,
        sampling_interval_seconds=sampling_interval_seconds,
        value_min=float(value_min),
        value_max=float(value_max),
        category=category,
    )


def _gaussian(length: int, center: float, width: float) -> np.ndarray:
    index = np.arange(length, dtype=np.float64)
    return np.exp(-0.5 * ((index - center) / max(width, 0.35)) ** 2)


def inject_pattern(
    values: np.ndarray,
    components: BaseComponents,
    pattern: str,
    start: int,
    end: int,
    magnitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject one pattern while preserving unrelated base factors."""

    if pattern not in ACTIVE_PATTERNS:
        raise ValueError(f"unknown pattern: {pattern}")
    if start < 0 or end < start or end >= len(values):
        raise ValueError("invalid inclusive anomaly interval")
    output = values.copy()
    width = end - start + 1
    local = np.arange(width, dtype=np.float64)

    if pattern in {"spike", "dip"}:
        pulse = magnitude * _gaussian(width, (width - 1) / 2.0, width / 6.0)
        output[start : end + 1] += pulse if pattern == "spike" else -pulse
    elif pattern in {"multi_spike", "multi_dip"}:
        signal = np.zeros(width, dtype=np.float64)
        count = int(rng.integers(2, 6))
        for center in np.linspace(0.12 * (width - 1), 0.88 * (width - 1), count):
            signal += magnitude * float(rng.uniform(0.65, 1.0)) * _gaussian(
                width, center, width / max(10.0, count * 5.0)
            )
        output[start : end + 1] += signal if pattern == "multi_spike" else -signal
    elif pattern == "sudden_increase":
        output[start : end + 1] += magnitude
    elif pattern == "sudden_decrease":
        output[start : end + 1] -= magnitude
    elif pattern == "periodic_pattern_break_by_point":
        output[start] += magnitude
    elif pattern == "periodic_pattern_break_by_sequence":
        phase = 2.0 * np.pi * local / max(5.0, width / 2.0) + np.pi / 2.0
        output[start : end + 1] += magnitude * np.sin(phase)
    elif pattern == "periodic_pattern_break_by_frequency":
        if components.period <= 0 or components.noise_level != "low":
            raise ValueError("frequency breaks require a low-noise periodic base")
        changed_period = components.period * float(rng.choice((0.5, 2.0)))
        phase_at_start = 2.0 * np.pi * start / components.period + components.phase
        replacement_phase = phase_at_start + 2.0 * np.pi * local / changed_period
        replacement = components.seasonal_amplitude * _waveform(
            components.seasonality, replacement_phase
        )
        output[start : end + 1] = (
            components.center[start : end + 1]
            + replacement
            + components.noise[start : end + 1]
        )
    elif pattern == "zero_values":
        output[start : end + 1] = 0.0
    return np.clip(output, components.value_min, components.value_max)


def _duration(
    pattern: str,
    length: int,
    period: float,
    rng: np.random.Generator,
) -> int:
    low, high = PATTERN_DURATION[pattern]
    if pattern == "periodic_pattern_break_by_sequence":
        low = min(high, max(low, int(round(0.5 * period))))
        high = min(high, max(low, int(round(2.0 * period))))
    elif pattern == "periodic_pattern_break_by_frequency":
        low = min(high, max(low, int(round(period))))
        high = min(high, max(low, int(round(4.0 * period))))
    return min(length - 2, int(rng.integers(low, high + 1)))


def _place_interval(
    width: int,
    length: int,
    occupied: np.ndarray,
    preferred_center: int,
) -> tuple[int, int]:
    candidates = sorted(
        range(0, length - width + 1),
        key=lambda start: abs((start + (width - 1) / 2.0) - preferred_center),
    )
    for start in candidates:
        end = start + width - 1
        if not occupied[start : end + 1].any():
            occupied[start : end + 1] = True
            return start, end
    raise ValueError("no non-overlapping interval remains")


def generate_series(
    sample_id: str,
    length: int,
    seed: int,
    *,
    patterns: Sequence[str] | None = None,
    sampling_interval_seconds: int = 300,
) -> SyntheticSeries:
    """Create one bounded record with zero to five non-overlapping intervals."""

    rng = np.random.default_rng(seed)
    requested = tuple(patterns or ())
    if len(requested) > 5 or len(set(requested)) > 4:
        raise ValueError("a record supports at most five intervals and four pattern types")
    periodic = any(pattern.startswith("periodic_pattern_break") for pattern in requested)
    components = generate_base_series(
        length,
        rng,
        sampling_interval_seconds=sampling_interval_seconds,
        require_periodic=periodic,
        require_low_noise=periodic,
    )
    values = components.values.copy()
    occupied = np.zeros(length, dtype=bool)
    labels: list[Prediction] = []
    anchors = np.linspace(
        int(0.12 * length),
        int(0.88 * length),
        len(requested),
        dtype=int,
    )
    for pattern, center in zip(requested, anchors, strict=True):
        if pattern not in ACTIVE_PATTERNS:
            raise ValueError(f"unknown pattern: {pattern}")
        width = _duration(pattern, length, components.period, rng)
        start, end = _place_interval(width, length, occupied, int(center))
        before = values.copy()
        local = before[max(0, start - width) : min(length, end + width + 1)]
        variability = max(float(np.std(local)), 0.02 * (components.value_max - components.value_min))
        magnitude = float(rng.uniform(2.0, 4.0) * variability)
        if pattern == "zero_values" and np.allclose(before[start : end + 1], 0.0):
            raise ValueError("zero-value anomalies require a non-zero base interval")
        values = inject_pattern(values, components, pattern, start, end, magnitude, rng)
        realized = float(np.max(np.abs(values[start : end + 1] - before[start : end + 1])))
        labels.append(Prediction(start, end, pattern, realized))

    return SyntheticSeries(
        sample_id=sample_id,
        values=tuple(float(value) for value in values),
        anomalies=tuple(sorted(labels, key=lambda item: (item.start, item.end))),
        sampling_interval_seconds=sampling_interval_seconds,
        factors=components.factors,
    )


def sample_series(
    sample_id: str,
    seed: int,
    *,
    force_anomaly: bool | None = None,
) -> SyntheticSeries:
    """Sample a complete record from the documented factor distributions."""

    rng = np.random.default_rng(seed)
    length = int(rng.choice(LENGTH_POOL)) if rng.random() < 0.75 else int(rng.integers(288, 4321))
    sampling_interval = int(rng.choice(SAMPLING_INTERVAL_POOL))
    anomaly_count = int(rng.choice((0, 1, 2, 3, 4, 5), p=(0.17, 0.30, 0.24, 0.16, 0.09, 0.04)))
    if force_anomaly is True:
        anomaly_count = max(1, anomaly_count)
    elif force_anomaly is False:
        anomaly_count = 0
    if anomaly_count:
        type_count = min(anomaly_count, int(rng.integers(1, min(4, anomaly_count) + 1)))
        selected = tuple(
            str(item)
            for item in rng.choice(
                ACTIVE_PATTERNS,
                size=type_count,
                replace=False,
                p=PATTERN_SAMPLING_WEIGHTS,
            )
        )
        patterns = tuple(selected[index % len(selected)] for index in range(anomaly_count))
    else:
        patterns = ()
    return generate_series(
        sample_id,
        length,
        seed + 7919,
        patterns=patterns,
        sampling_interval_seconds=sampling_interval,
    )
