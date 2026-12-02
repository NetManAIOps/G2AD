#!/usr/bin/env python3
"""Validate or run Stage-1 global anomaly-detection SFT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from g2ad.training import check_config_file, run_sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/stage1_sft.yaml"))
    parser.add_argument("--run", action="store_true", help="Start GPU training after validation.")
    args = parser.parse_args()
    print(json.dumps(check_config_file(args.config), indent=2))
    if args.run:
        run_sft(args.config)


if __name__ == "__main__":
    main()
