#!/usr/bin/env python3
"""Generate the bundled synthetic examples for all training stages."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from g2ad.data_engine import generate_series
from g2ad.datasets import write_jsonl
from g2ad.multivariate import render_multichannel
from g2ad.trajectory import (
    build_evaluation_record,
    build_grpo_record,
    build_stage1_record,
    build_warmup_records,
    render_global_for_record,
)


PATTERN_GROUPS = (
    ("spike", "dip"),
    ("multi_spike", "multi_dip"),
    ("sudden_increase", "sudden_decrease"),
    ("periodic_pattern_break_by_point", "periodic_pattern_break_by_sequence"),
    ("periodic_pattern_break_by_frequency", "zero_values"),
    (),
)


def _write_multivariate_example(output: Path) -> None:
    rng = np.random.default_rng(20260715)
    index = np.arange(1440, dtype=np.float64)
    base = 0.55 * np.sin(2.0 * np.pi * index / 144.0)
    values = np.column_stack(
        [
            base + 0.04 * rng.normal(size=len(index)),
            0.8 * np.sin(2.0 * np.pi * index / 144.0 + 0.4) + 0.03 * rng.normal(size=len(index)),
            1.2 * base + 0.04 * rng.normal(size=len(index)),
            -0.9 * base + 0.04 * rng.normal(size=len(index)),
            0.4 * np.sin(2.0 * np.pi * index / 72.0) + 0.03 * rng.normal(size=len(index)),
        ]
    )
    values[410:461] += np.asarray([0.55, 0.45, 0.60, 0.50, 0.40])
    values[970:1021, 2] += 0.55
    values[970:1021, 3] -= 0.55
    image = output / "images/multivariate_global.png"
    render_multichannel(values, image)
    write_jsonl(
        output / "multivariate_example.jsonl",
        [
            {
                "sample_id": "multivariate-example",
                "values": values.tolist(),
                "sampling_interval_seconds": 60,
                "image": "images/multivariate_global.png",
                "truth": [
                    {"start": 410, "end": 460, "pattern": "sudden_increase", "amplitude": 0.6},
                    {"start": 970, "end": 1020, "pattern": "relationship_break", "amplitude": 0.55},
                ],
            }
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "data/examples")
    args = parser.parse_args()
    output = args.output.resolve()
    image_dir = output / "images"
    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    stage1 = []
    warmup = []
    grpo = []
    evaluation = []
    for index, patterns in enumerate(PATTERN_GROUPS):
        series = generate_series(
            sample_id=f"synthetic-{index:03d}",
            length=288,
            seed=20260715 + index,
            patterns=patterns,
        )
        global_name = f"{series.sample_id}_global.png"
        render_global_for_record(series, image_dir / global_name)
        relative_global = f"images/{global_name}"
        stage1.append(build_stage1_record(series, relative_global))
        warmup.extend(
            build_warmup_records(
                series,
                relative_global,
                image_dir / series.sample_id,
                f"images/{series.sample_id}",
            )
        )
        grpo.append(build_grpo_record(series, relative_global))
        evaluation.append(build_evaluation_record(series, relative_global))

    write_jsonl(output / "stage1_train.jsonl", stage1)
    write_jsonl(output / "stage2_warmup_train.jsonl", warmup)
    write_jsonl(output / "stage2_grpo_train.jsonl", grpo)
    write_jsonl(output / "evaluation.jsonl", evaluation)
    _write_multivariate_example(output)
    print(f"Generated {len(stage1)} Stage-1, {len(warmup)} warm-up, and {len(grpo)} GRPO rows.")


if __name__ == "__main__":
    main()
