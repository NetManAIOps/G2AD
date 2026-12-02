#!/usr/bin/env python3
"""Run the lightweight package checks without loading model weights."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from g2ad.datasets import read_jsonl
from g2ad.evaluate import parse_answer
from g2ad.grpo_runtime import InspectEnvironment
from g2ad.inspect import ActiveInspectionRuntime, InspectRequest, Prediction
from g2ad.multivariate import MultivariateInspectExecutor
from g2ad.prompting import append_output_format_guide, load_output_format_guide
from g2ad.render import extrema_preserving_envelope
from g2ad.rewards import REWARD_FUNCTIONS
from g2ad.training import check_config_file


def main() -> None:
    examples = PACKAGE_ROOT / "data/examples"
    stage1 = read_jsonl(examples / "stage1_train.jsonl")
    warmup = read_jsonl(examples / "stage2_warmup_train.jsonl")
    grpo = read_jsonl(examples / "stage2_grpo_train.jsonl")
    evaluation = read_jsonl(examples / "evaluation.jsonl")
    multivariate = read_jsonl(examples / "multivariate_example.jsonl")
    output_guide = load_output_format_guide()
    required_guide_text = (
        "Field definitions:",
        "Format example only:",
        '[(120, 123, "spike", 4.2), (662, 665, "dip", 3.7)]',
        "If no anomaly is detected, return:",
    )
    if not all(text in output_guide for text in required_guide_text):
        raise RuntimeError("the canonical output guide is incomplete")
    original_user_prompt = "Original task prompt"
    guided_user_prompt = append_output_format_guide(original_user_prompt)
    if not guided_user_prompt.startswith(original_user_prompt + "\n\n"):
        raise RuntimeError("the output guide changed the original user prompt")
    if not guided_user_prompt.endswith(output_guide):
        raise RuntimeError("the output guide was not appended verbatim")
    if len(stage1) != 6 or len(grpo) != 6 or len(evaluation) != 6:
        raise RuntimeError("example row counts differ from the released bundle")
    if not any(row["target_kind"] == "inspect" for row in warmup):
        raise RuntimeError("warm-up examples omit next-inspect continuations")
    if not any(row["target_kind"] == "answer" for row in warmup):
        raise RuntimeError("warm-up examples omit terminal continuations")
    if not any(row["target"].count("<tool_call>") > 1 for row in warmup):
        raise RuntimeError("warm-up examples omit same-round Multi-Candidate calls")
    for row in stage1 + warmup:
        if len(row["images"]) != len(row["image_manifest"]):
            raise RuntimeError("image manifest order differs from the image list")
        prompt = json.dumps(row["messages"], ensure_ascii=False)
        if "source_values" in prompt:
            raise RuntimeError("an SFT prompt exposes numerical source state")
        if "<ts><ts/>" in prompt:
            raise RuntimeError("a vision prompt retained the numerical-model placeholder")
        user_text = row["messages"][1]["content"][1]["text"]
        if not user_text.endswith(output_guide):
            raise RuntimeError("an SFT user prompt does not end with the canonical output guide")
        for image in row["images"]:
            if not (examples / image).is_file():
                raise RuntimeError(f"missing example image: {image}")
        if row["target_kind"] == "inspect":
            if "<answer>" in row["target"]:
                raise RuntimeError("an inspect continuation also contains an answer")
            identifiers = re.findall(r'"anomaly":(\d+)', row["target"])
            if len(identifiers) != len(set(identifiers)):
                raise RuntimeError("a Gaze round requests a candidate more than once")
        elif "<tool_call>" in row["target"]:
            raise RuntimeError("a terminal continuation also contains a tool call")
    for row in grpo:
        prompt = json.dumps(row["prompt"], ensure_ascii=False)
        if row["solution"] in prompt or "private_values" in prompt:
            raise RuntimeError("a GRPO prompt exposes private labels or numerical tool state")
        if not parse_answer(row["solution"], row["sequence_length"]).valid:
            raise RuntimeError("a GRPO solution is invalid")
        user_text = row["prompt"][1]["content"][1]["text"]
        if not user_text.endswith(output_guide):
            raise RuntimeError("a GRPO user prompt does not end with the canonical output guide")
    if not parse_answer("<answer>[]</answer>", 16).valid:
        raise RuntimeError("strict parser rejected the empty list")
    if not parse_answer('<answer>[(2, 3, "spike", 1.0)]</answer>', 16).valid:
        raise RuntimeError("strict parser rejected a valid tuple list")
    if not parse_answer('<think>reasoning</think><answer>[]</answer>', 16).valid:
        raise RuntimeError("strict parser rejected a reasoning-prefixed terminal answer")
    if parse_answer('explanation <answer>[]</answer>', 16).valid:
        raise RuntimeError("strict parser accepted an unstructured prefix")
    with Image.open(examples / stage1[0]["images"][0]) as global_image:
        if global_image.size != (2048, 512):
            raise RuntimeError("global image dimensions differ from the paper")
    local_reference = next(
        entry["image"]
        for row in warmup
        for entry in row["image_manifest"]
        if entry["kind"] == "local"
    )
    with Image.open(examples / local_reference) as local_image:
        if local_image.size != (1024, 256):
            raise RuntimeError("local image dimensions differ from the paper")
    indices = np.arange(4320)
    envelope_x, _ = extrema_preserving_envelope(indices, np.sin(indices), 2048)
    if len(envelope_x) > 2048 or envelope_x[0] != 0 or envelope_x[-1] != 4319:
        raise RuntimeError("global min-max envelope exceeded its pixel-width budget")

    sample = next(row for row in grpo if row["expected_inspections"] > 0)
    with tempfile.TemporaryDirectory(prefix="g2ad-preflight-") as temporary:
        environment = InspectEnvironment(temporary)
        environment.reset(**sample)
        response = asyncio.run(environment.inspect(0, 0, 31))
        if [part["type"] for part in response] != ["text", "image"]:
            raise RuntimeError("inspect did not return text plus a local chart")
        accepted = environment.inspection_count
        asyncio.run(environment.inspect(1, 20, 10))
        if environment.inspection_count != accepted:
            raise RuntimeError("an invalid request consumed an accepted inspection")
        for _ in range(3):
            asyncio.run(environment.inspect(7, 0, 31))
        exhausted = asyncio.run(environment.inspect(7, 0, 31))
        if "candidate_depth_exhausted" not in exhausted[0]["text"]:
            raise RuntimeError("the per-candidate accepted-view limit was not enforced")
        for reward in REWARD_FUNCTIONS:
            kwargs = {
                "completions": [sample["solution"]],
                "solution": [sample["solution"]],
                "sequence_length": [sample["sequence_length"]],
                "expected_inspections": [sample["expected_inspections"]],
                "environments": [environment],
            }
            value = float(reward(**kwargs)[0])
            if not 0.0 <= value <= 1.0:
                raise RuntimeError(f"reward {reward.__name__} is outside [0, 1]")
        multi = multivariate[0]
        multi_result = MultivariateInspectExecutor(multi["values"], temporary).execute(
            0, 400, 470, channels=[0, 2, 3]
        )
        if not multi_result.accepted or multi_result.channels != (0, 2, 3):
            raise RuntimeError("channel-selective multivariate inspection failed")
        runtime = ActiveInspectionRuntime(
            sample["private_values"],
            {0: Prediction(4, 12, "candidate", 0.1), 1: Prediction(20, 30, "candidate", 0.1)},
            temporary,
        )
        runtime_results = runtime.inspect_round(
            [InspectRequest(0, 0, 16), InspectRequest(1, 16, 36)]
        )
        runtime.revise_round(runtime_results, {0: None, 1: None})

    configs = [
        check_config_file(ROOT / "configs/stage1_sft.yaml"),
        check_config_file(ROOT / "configs/stage2_warmup_sft.yaml"),
        check_config_file(ROOT / "configs/stage2_grpo.yaml"),
    ]
    print(
        json.dumps(
            {
                "status": "passed",
                "stage1_rows": len(stage1),
                "warmup_rows": len(warmup),
                "grpo_rows": len(grpo),
                "evaluation_rows": len(evaluation),
                "multivariate_rows": len(multivariate),
                "configs": configs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
