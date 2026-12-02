"""Small JSONL dataset helpers shared by all training entry points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).resolve()
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number} is not an object")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return destination


class ContinuationDataset:
    """Resolve image references while preserving continuation targets."""

    def __init__(self, jsonl_path: str | Path):
        self.path = Path(jsonl_path).resolve()
        self.rows = read_jsonl(self.path)
        if not self.rows:
            raise ValueError("training dataset is empty")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = dict(self.rows[index])
        images = row.get("images")
        if not isinstance(images, list) or not images:
            raise ValueError("each SFT row requires a non-empty images list")
        row["images"] = [str((self.path.parent / item).resolve()) for item in images]
        if not isinstance(row.get("messages"), list) or not isinstance(row.get("target"), str):
            raise ValueError("each SFT row requires messages and a string target")
        return row

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for index in range(len(self)):
            yield self[index]
