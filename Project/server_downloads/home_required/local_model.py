"""Load local Hugging Face causal LMs (Qwen2/Qwen3, etc.) for emo-llm experiments."""
import json
from pathlib import Path
from typing import Optional, Union

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from LLMs.instrument_qwen3 import make_hooked_qwen3

DEFAULT_LOCAL_BASE = Path(r"D:\download\Qwen3-0.6B-base")
HOOKED_QWEN_TYPES = {"qwen2", "qwen3"}
NATIVE_HOOKED_LOADERS = {
    "olmo": ("LLMs.my_olmo", "OlmoForCausalLM"),
}


def _local_files_only(model_path: Path) -> bool:
    return model_path.exists() and (model_path / "model.safetensors").exists()


def load_local_model(
    model_path: str,
    device_map: str = "cpu",
    logger=None,
):
    """Load a full local causal LM and attach mechanistic-interpretability hooks."""
    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(
        str(model_path),
        local_files_only=_local_files_only(model_path),
    )

    if logger:
        logger.info(f"Loading local model ({config.model_type}) from: {model_path}")

    supported = sorted(HOOKED_QWEN_TYPES | set(NATIVE_HOOKED_LOADERS))
    if config.model_type not in HOOKED_QWEN_TYPES and config.model_type not in NATIVE_HOOKED_LOADERS:
        raise ValueError(
            f"Unsupported local model_type={config.model_type!r}. Supported: {supported}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        padding_side="left",
        local_files_only=_local_files_only(model_path),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float32 if device_map == "cpu" else torch.bfloat16
    local_only = _local_files_only(model_path)

    if config.model_type in NATIVE_HOOKED_LOADERS:
        module_name, class_name = NATIVE_HOOKED_LOADERS[config.model_type]
        model_cls = getattr(__import__(module_name, fromlist=[class_name]), class_name)
        model = model_cls.from_pretrained(
            str(model_path),
            device_map=device_map,
            torch_dtype=dtype,
            local_files_only=local_only,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            device_map=device_map,
            torch_dtype=dtype,
            local_files_only=local_only,
        )
        model = make_hooked_qwen3(model)

    return model, tokenizer, str(model_path)


load_local_qwen3 = load_local_model


def resolve_base_model_path(adapter_path: Path, base_model_path: Optional[str]) -> str:
    if base_model_path:
        return base_model_path
    with open(adapter_path / "adapter_config.json", encoding="utf-8") as f:
        configured = json.load(f)["base_model_name_or_path"]
    if DEFAULT_LOCAL_BASE.joinpath("model.safetensors").exists():
        return str(DEFAULT_LOCAL_BASE)
    return configured


def load_j1_nano(
    adapter_path: str,
    base_model_path: Optional[str] = None,
    device_map: str = "cpu",
    merge_lora: bool = True,
    logger=None,
):
    adapter_path = Path(adapter_path)
    base_path = resolve_base_model_path(adapter_path, base_model_path)

    if logger:
        logger.info(f"Loading base model from: {base_path}")
        logger.info(f"Loading LoRA adapter from: {adapter_path}")

    local_only = _local_files_only(Path(base_path))

    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter_path),
        padding_side="left",
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float32 if device_map == "cpu" else torch.bfloat16
    base = AutoModelForCausalLM.from_pretrained(
        base_path,
        device_map=device_map,
        torch_dtype=dtype,
        local_files_only=local_only,
    )
    model = PeftModel.from_pretrained(
        base,
        str(adapter_path),
        local_files_only=True,
    )
    if merge_lora:
        model = model.merge_and_unload()

    model = make_hooked_qwen3(model)
    return model, tokenizer, str(base_path)
