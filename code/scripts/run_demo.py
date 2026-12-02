#!/usr/bin/env python3
"""Run a CPU-only inspect, parse, and evaluation example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from g2ad.datasets import read_jsonl
from g2ad.evaluate import evaluate_predictions, parse_answer
from g2ad.inspect import InspectExecutor, InspectRequest, Prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "demo_output")
    args = parser.parse_args()
    rows = read_jsonl(PACKAGE_ROOT / "data/examples/stage2_grpo_train.jsonl")
    row = next(item for item in rows if item["expected_inspections"] > 0)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    parsed = parse_answer(row["solution"], row["sequence_length"])
    if not parsed.valid:
        raise RuntimeError("bundled solution did not pass the strict parser")
    first = parsed.predictions[0]
    inspect_result = InspectExecutor(row["private_values"], output).execute(
        InspectRequest(0, first.start - 4, first.end + 4)
    )
    truth = [Prediction(*item.as_tuple()) for item in parsed.predictions]
    metrics = evaluate_predictions(
        truth,
        parsed.predictions,
        row["sequence_length"],
    )
    result = {
        "sample_id": row["sample_id"],
        "inspect": inspect_result.to_dict(),
        "strict_parse_valid": parsed.valid,
        "evaluation": metrics.to_dict(),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
