#!/usr/bin/env python3
"""Evaluate complete source series and macro-average their scores."""

from __future__ import annotations

import argparse
import json
from math import fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2ad.datasets import read_jsonl
from g2ad.evaluate import evaluate_predictions, parse_answer
from g2ad.inspect import Prediction


def _mean(values: list[float]) -> float:
    return fsum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.predictions)
    valid = 0
    per_series = []
    for row in rows:
        length = int(row["sequence_length"])
        outcome = parse_answer(str(row["completion"]), length)
        valid += int(outcome.valid)
        truth = [
            Prediction(
                int(item["start"]),
                int(item["end"]),
                str(item["pattern"]),
                float(item["amplitude"]),
            )
            for item in row["truth"]
        ]
        predictions = list(outcome.predictions) if outcome.valid else []
        metrics = evaluate_predictions(truth, predictions, length)
        per_series.append({"sample_id": row.get("sample_id"), **metrics.to_dict()})
    raw_standard = [item["raw"]["standard_f1"] for item in per_series]
    raw_range = [item["raw"]["range_f1"] for item in per_series]
    oracle_standard = [item["oracle"]["standard_f1"]["score"] for item in per_series]
    oracle_range = [item["oracle"]["range_f1"]["score"] for item in per_series]
    print(
        json.dumps(
            {
                "cases": len(rows),
                "parse_valid_rate": valid / len(rows) if rows else 0.0,
                "macro_average": {
                    "raw": {
                        "standard_f1": _mean(raw_standard),
                        "range_f1": _mean(raw_range),
                    },
                    "oracle": {
                        "standard_f1": _mean(oracle_standard),
                        "range_f1": _mean(oracle_range),
                    },
                },
                "per_series": per_series,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
