#!/usr/bin/env python3
"""Build scalable synthetic corpora in the released training schemas."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2ad.data_engine import sample_series
from g2ad.datasets import write_jsonl
from g2ad.trajectory import (
    build_grpo_record,
    build_stage1_record,
    build_warmup_records,
    render_global_for_record,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage1", "warmup", "grpo"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument(
        "--inspect-fraction",
        type=float,
        default=7870 / 20000,
        help="Warm-up rows whose target is the next inspect call.",
    )
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError("count must be positive")
    if not 0.0 <= args.inspect_fraction <= 1.0:
        raise ValueError("inspect-fraction must lie in [0, 1]")
    output = args.output.resolve()
    image_dir = output / "images"
    output.mkdir(parents=True, exist_ok=True)

    inspect_slots: set[int] = set()
    if args.stage == "warmup":
        import numpy as np

        generator = np.random.default_rng(args.seed)
        target_count = round(args.count * args.inspect_fraction)
        inspect_slots = set(
            int(value) for value in generator.choice(args.count, target_count, replace=False)
        )

    def rows():
        for index in range(args.count):
            needs_inspect = args.stage == "warmup" and index in inspect_slots
            series = sample_series(
                f"train-{index:06d}",
                args.seed + index,
                force_anomaly=True if needs_inspect else None,
            )
            global_name = f"{series.sample_id}_global.png"
            render_global_for_record(series, image_dir / global_name)
            global_ref = f"images/{global_name}"
            if args.stage == "stage1":
                yield build_stage1_record(series, global_ref)
            elif args.stage == "grpo":
                yield build_grpo_record(series, global_ref)
            else:
                candidates = build_warmup_records(
                    series,
                    global_ref,
                    image_dir / series.sample_id,
                    f"images/{series.sample_id}",
                    inspect_target_round=(args.seed + index) % 3 if needs_inspect else None,
                )
                if needs_inspect:
                    yield next(
                        item
                        for item in reversed(candidates)
                        if item["target_kind"] == "inspect"
                    )
                else:
                    yield next(item for item in reversed(candidates) if item["target_kind"] == "answer")

    dataset_name = {
        "stage1": "stage1_train.jsonl",
        "warmup": "stage2_warmup_train.jsonl",
        "grpo": "stage2_grpo_train.jsonl",
    }[args.stage]
    write_jsonl(output / dataset_name, rows())
    print(f"Wrote {args.count} {args.stage} rows to {output / dataset_name}")


if __name__ == "__main__":
    main()
