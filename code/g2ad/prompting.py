"""Shared prompt loading for training records and untrained baselines."""

from __future__ import annotations

from pathlib import Path


PROMPT_DIRECTORY = Path(__file__).resolve().parents[1] / "prompts"


def load_output_format_guide() -> str:
    """Load the terminal-output contract used by the released experiments."""

    return (PROMPT_DIRECTORY / "output_format.txt").read_text(encoding="utf-8").strip()


def append_output_format_guide(user_prompt: str) -> str:
    """Append the guide to a user prompt without changing the system message."""

    if not isinstance(user_prompt, str):
        raise TypeError("user_prompt must be a string")
    return user_prompt.rstrip() + "\n\n" + load_output_format_guide()
