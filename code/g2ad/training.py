"""Runnable Stage-1 SFT, Stage-2 warm-up SFT, and Stage-2 GRPO entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .datasets import ContinuationDataset, read_jsonl
from .grpo_runtime import make_environment_factory
from .rewards import REWARD_FUNCTIONS, REWARD_WEIGHTS


STAGE_REQUIREMENTS = {
    "stage1_sft": {"max_steps": 200, "global_batch_size": 64},
    "stage2_warmup_sft": {"max_steps": 50, "global_batch_size": 512},
    "stage2_grpo": {"max_steps": 300, "num_generations": 8},
}


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("training config root must be a mapping")
    return value, config_path


def _resolve(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_path.parent / path).resolve()


def _model_reference(config_path: Path, value: str) -> str:
    """Resolve local checkpoint references while retaining Hub identifiers."""

    if value.startswith(("./", "../", "/")):
        return str(_resolve(config_path, value))
    return value


def validate_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    stage = config.get("stage")
    if stage not in STAGE_REQUIREMENTS:
        raise ValueError(f"stage must be one of {sorted(STAGE_REQUIREMENTS)}")
    for key in ("model_name_or_path", "dataset", "output_dir", "seed", "max_steps"):
        if key not in config:
            raise ValueError(f"missing config field: {key}")
    if int(config["max_steps"]) != STAGE_REQUIREMENTS[stage]["max_steps"]:
        raise ValueError(f"{stage} max_steps must match the paper configuration")
    if int(config["seed"]) != 20260715:
        raise ValueError("the released experiment seed is 20260715")
    if stage.endswith("sft"):
        world = int(config.get("world_size", 8))
        micro = int(config["per_device_train_batch_size"])
        accumulation = int(config["gradient_accumulation_steps"])
        global_batch = world * micro * accumulation
        expected = STAGE_REQUIREMENTS[stage]["global_batch_size"]
        if global_batch != expected:
            raise ValueError(f"{stage} global batch is {global_batch}, expected {expected}")
        if stage == "stage1_sft":
            rates = tuple(
                float(config[key])
                for key in ("language_lr", "vision_lr", "merger_lr")
            )
            if rates != (1e-5, 1e-5, 1e-5):
                raise ValueError("Stage-1 SFT uses learning rate 1e-5 for the full model")
        if stage == "stage2_warmup_sft":
            if float(config.get("warmup_ratio", -1.0)) != 0.05:
                raise ValueError("Stage-2 warm-up SFT uses warmup ratio 0.05")
            if int(config.get("max_length", -1)) != 12288:
                raise ValueError("Stage-2 warm-up SFT uses maximum sequence length 12288")
            rates = tuple(
                float(config[key])
                for key in ("language_lr", "vision_lr", "merger_lr")
            )
            if rates != (1e-5, 1e-6, 1e-5):
                raise ValueError("Stage-2 warm-up learning-rate families differ from the paper")
    else:
        if int(config.get("num_generations", 0)) != 8:
            raise ValueError("Stage-2 GRPO uses eight trajectories per prompt")
        world = int(config.get("world_size", 8))
        global_batch = (
            world
            * int(config["per_device_train_batch_size"])
            * int(config["gradient_accumulation_steps"])
        )
        if global_batch != 32:
            raise ValueError(f"Stage-2 GRPO global batch is {global_batch}, expected 32")
        numeric = {
            "learning_rate": 2e-6,
            "temperature": 1.0,
            "beta": 0.002,
            "epsilon": 0.20,
            "epsilon_high": 0.28,
        }
        for key, value in numeric.items():
            if float(config.get(key, -1.0)) != value:
                raise ValueError(f"Stage-2 GRPO requires {key}={value}")
        weights = tuple(float(value) for value in config.get("reward_weights", ()))
        if weights != REWARD_WEIGHTS:
            raise ValueError("GRPO reward weights differ from the released objective")
        expected = {
            "top_k": 5,
            "max_completion_length": 6000,
            "vllm_max_model_length": 32768,
            "max_accepted_inspections_per_candidate": 3,
        }
        for key, value in expected.items():
            if int(config.get(key, -1)) != value:
                raise ValueError(f"Stage-2 GRPO requires {key}={value}")
    return {"stage": stage, "status": "valid"}


class QwenVisionContinuationCollator:
    """Mask the prompt and supervise only the current assistant continuation."""

    def __init__(self, processor: Any, max_length: int):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = int(max_length)
        self.tokenizer.padding_side = "right"

    def _prompt(self, row: Mapping[str, Any]) -> str:
        options = {"tokenize": False, "add_generation_prompt": True}
        if row.get("tools"):
            options["tools"] = row["tools"]
        return self.processor.apply_chat_template(row["messages"], **options)

    def _expanded_prompt_ids(self, prompt: str, counts: Sequence[int]) -> list[int]:
        token = self.processor.image_token
        pieces = prompt.split(token)
        if len(pieces) - 1 != len(counts):
            raise RuntimeError("prompt image placeholders differ from supplied images")
        expanded = [pieces[0]]
        for count, suffix in zip(counts, pieces[1:], strict=True):
            expanded.extend((token * int(count), suffix))
        return self.tokenizer("".join(expanded), add_special_tokens=False)["input_ids"]

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from PIL import Image

        prompts = [self._prompt(row) for row in rows]
        eos = self.tokenizer.eos_token
        if not eos:
            raise RuntimeError("tokenizer lacks an EOS token")
        texts = [
            prompt + row["target"] + eos
            for prompt, row in zip(prompts, rows, strict=True)
        ]
        images = []
        image_counts = []
        for row in rows:
            image_counts.append(len(row["images"]))
            for path in row["images"]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
        encoded = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
        missing = required - set(encoded)
        if missing:
            raise RuntimeError(f"processor omitted inputs: {sorted(missing)}")
        lengths = encoded["attention_mask"].sum(dim=1)
        if int(lengths.max()) > self.max_length:
            raise RuntimeError(f"batch exceeds max_length={self.max_length}")
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        merge_size = int(self.processor.image_processor.merge_size)
        grid_cursor = 0
        for row_index, (prompt, count) in enumerate(zip(prompts, image_counts, strict=True)):
            grids = encoded["image_grid_thw"][grid_cursor : grid_cursor + count]
            grid_cursor += count
            visual_counts = [int(grid.prod().item() // (merge_size**2)) for grid in grids]
            prefix = self._expanded_prompt_ids(prompt, visual_counts)
            observed = encoded["input_ids"][row_index, : len(prefix)].tolist()
            if observed != prefix:
                raise RuntimeError("prompt is not an exact prefix of the supervised sequence")
            labels[row_index, : len(prefix)] = -100
        if not torch.any(labels != -100):
            raise RuntimeError("batch contains no supervised continuation token")
        encoded["labels"] = labels
        return dict(encoded)


def _optimizer_groups(model: Any, config: Mapping[str, Any]):
    families: dict[str, list[Any]] = {"language": [], "vision": [], "merger": []}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(True)
        if name.startswith("model.visual.merger."):
            families["merger"].append(parameter)
        elif name.startswith("model.visual."):
            families["vision"].append(parameter)
        else:
            families["language"].append(parameter)
    if any(not values for values in families.values()):
        raise RuntimeError("model parameter names do not expose all three learning-rate families")
    return [
        {"params": families["language"], "lr": float(config["language_lr"])},
        {"params": families["vision"], "lr": float(config["vision_lr"])},
        {"params": families["merger"], "lr": float(config["merger_lr"])},
    ]


def run_sft(config_file: str | Path) -> None:
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    config, config_path = load_config(config_file)
    validate_training_config(config)
    if config["stage"] not in {"stage1_sft", "stage2_warmup_sft"}:
        raise ValueError("run_sft requires an SFT config")
    set_seed(int(config["seed"]))
    dataset = ContinuationDataset(_resolve(config_path, str(config["dataset"])))
    model_reference = _model_reference(config_path, str(config["model_name_or_path"]))
    processor = AutoProcessor.from_pretrained(
        model_reference, trust_remote_code=bool(config.get("trust_remote_code", True))
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_reference,
        trust_remote_code=bool(config.get("trust_remote_code", True)),
        dtype=torch.bfloat16,
        attn_implementation=config.get("attn_implementation", "sdpa"),
    )
    output_dir = _resolve(config_path, str(config["output_dir"]))
    deepspeed = _resolve(config_path, str(config["deepspeed"]))
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=int(config["max_steps"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["language_lr"]),
        warmup_steps=int(config.get("warmup_steps", 0)),
        warmup_ratio=float(config.get("warmup_ratio", 0.0)),
        save_strategy="steps",
        save_steps=int(config["save_steps"]),
        save_only_model=True,
        logging_steps=int(config.get("logging_steps", 1)),
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        dataloader_num_workers=int(config.get("dataloader_num_workers", 4)),
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
        deepspeed=str(deepspeed),
        report_to=[],
    )
    optimizer = torch.optim.AdamW(_optimizer_groups(model, config), weight_decay=0.0)
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=dataset,
        data_collator=QwenVisionContinuationCollator(processor, int(config["max_length"])),
        optimizers=(optimizer, None),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    processor.save_pretrained(output_dir)


def run_grpo(config_file: str | Path) -> None:
    from datasets import Dataset
    from PIL import Image
    from transformers import AutoProcessor, set_seed
    from trl import GRPOConfig, GRPOTrainer

    config, config_path = load_config(config_file)
    validate_training_config(config)
    if config["stage"] != "stage2_grpo":
        raise ValueError("run_grpo requires the Stage-2 GRPO config")
    set_seed(int(config["seed"]))
    dataset_path = _resolve(config_path, str(config["dataset"]))
    records = read_jsonl(dataset_path)
    prepared = []
    for row in records:
        item = dict(row)
        with Image.open((dataset_path.parent / item["image"]).resolve()) as image:
            item["image"] = image.convert("RGB").copy()
        prepared.append(item)
    dataset = Dataset.from_list(prepared)
    output_dir = _resolve(config_path, str(config["output_dir"]))
    arguments = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=int(config["max_steps"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["learning_rate"]),
        warmup_ratio=float(config["warmup_ratio"]),
        num_generations=int(config["num_generations"]),
        num_iterations=int(config["num_iterations"]),
        max_completion_length=int(config["max_completion_length"]),
        max_tool_calling_iterations=None,
        temperature=float(config["temperature"]),
        top_p=float(config["top_p"]),
        top_k=int(config["top_k"]),
        beta=float(config["beta"]),
        epsilon=float(config["epsilon"]),
        epsilon_high=float(config["epsilon_high"]),
        reward_weights=list(REWARD_WEIGHTS),
        use_vllm=bool(config["use_vllm"]),
        vllm_mode=str(config["vllm_mode"]),
        vllm_tensor_parallel_size=int(config["vllm_tensor_parallel_size"]),
        vllm_gpu_memory_utilization=float(config["vllm_gpu_memory_utilization"]),
        vllm_max_model_length=int(config["vllm_max_model_length"]),
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        save_strategy="steps",
        save_steps=int(config["save_steps"]),
        save_only_model=True,
        logging_steps=int(config.get("logging_steps", 1)),
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
        deepspeed=str(_resolve(config_path, str(config["deepspeed"]))),
        report_to=[],
    )
    processor = AutoProcessor.from_pretrained(
        _model_reference(config_path, str(config["model_name_or_path"])),
        trust_remote_code=bool(config.get("trust_remote_code", True)),
    )
    trainer = GRPOTrainer(
        model=_model_reference(config_path, str(config["model_name_or_path"])),
        reward_funcs=list(REWARD_FUNCTIONS),
        args=arguments,
        train_dataset=dataset,
        processing_class=processor,
        environment_factory=make_environment_factory(
            output_dir / "inspect_views",
            max_accepted_inspections_per_candidate=int(
                config["max_accepted_inspections_per_candidate"]
            ),
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    processor.save_pretrained(output_dir)


def check_config_file(path: str | Path) -> dict[str, Any]:
    config, config_path = load_config(path)
    result = validate_training_config(config)
    dataset = _resolve(config_path, str(config["dataset"]))
    rows = read_jsonl(dataset)
    result.update({"dataset": str(dataset), "rows": len(rows)})
    return result
