"""Core components for the G2AD framework."""

from .data_engine import ACTIVE_PATTERNS, SyntheticSeries, generate_series, sample_series
from .evaluate import evaluate_predictions, format_answer, parse_answer
from .inspect import (
    ActiveInspectionRuntime,
    CandidateController,
    InspectExecutor,
    InspectRequest,
    InspectResult,
    Prediction,
)
from .multivariate import (
    MultivariateInspectExecutor,
    render_multichannel,
    render_multichannel_groups,
)
from .prompting import append_output_format_guide, load_output_format_guide

__all__ = [
    "ActiveInspectionRuntime",
    "CandidateController",
    "InspectExecutor",
    "InspectRequest",
    "InspectResult",
    "Prediction",
    "MultivariateInspectExecutor",
    "ACTIVE_PATTERNS",
    "SyntheticSeries",
    "append_output_format_guide",
    "evaluate_predictions",
    "format_answer",
    "load_output_format_guide",
    "parse_answer",
    "generate_series",
    "sample_series",
    "render_multichannel",
    "render_multichannel_groups",
]
