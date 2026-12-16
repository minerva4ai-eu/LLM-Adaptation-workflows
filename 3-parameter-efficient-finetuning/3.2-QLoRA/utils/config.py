"""Configuration loading: YAML defaults + per-model overrides + .env path resolution."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

CONFIG_DIR = Path(__file__).parent.parent / "configs"
_ENV_VAR_RE = re.compile(r"\$\{([^}^{]+)\}")


@dataclass(frozen=True)
class DatasetConfig:
    path: str
    test_size: float
    shuffle: bool
    subsample: int | None
    val_subsample: int | None
    max_length: int
    

@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    optim: str
    warmup_steps: int
    logging_steps: int
    dataloader_num_workers: int
    output_dir: Path


@dataclass(frozen=True)
class ModelConfig:
    name: str
    path: Path
    torch_dtype: str
    

@dataclass(frozen=True)
class LoRASettings:  # avoid clashing with peft.LoraConfig
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]


@dataclass(frozen=True)
class QuantizationConfig:
    """4-bit quantization settings for QLoRA."""
    
    load_in_4bit: bool
    compute_dtype: str
    quant_type: str
    double_quant: bool


@dataclass
class TrainConfig:
    seed: int
    dataset: DatasetConfig
    training: TrainingConfig
    model: ModelConfig
    lora: LoRASettings
    quantization: QuantizationConfig
    

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _expand_str(value: str) -> str:
    """Expand ``${VAR}`` placeholders in one string.
    
    A variable that is set but empty (``MODELS_DIR=`` in .env) expands to nothing,
    keeping only the literal YAML text: ``${MODELS_DIR}/repo/x`` becomes ``repo/x``.
    A variable that is not set at all is a configuration mistake and raises
    """
    had_empty = False
    
    def replace (match: re.Match[str]) -> str:
        nonlocal had_empty
        var = match.group(1)
        if var not in os.environ:
            raise ValueError(f"Environment variable '{var}` is not set; define it in .env or your shell")
        if os.environ[var] == "":
            had_empty = True
        return os.environ[var]
    
    expanded = _ENV_VAR_RE.sub(replace, value)
    if had_empty:
        # Drop the separators left behind by empty expansions
        expanded = re.sub(r"/+", "/", expanded).lstrip("/")
    return expanded


def _expand_env(value: Any) -> Any:
    # Resolve ${VAR} placeholders from the environment; fail loudly if unset.
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]    
    if isinstance(value, str):
        return _expand_str(value)
    return value


def load_config(model_name: str | None = None, dotenv: Path | None = None) -> TrainConfig:
    """Load the training configuration for a model.
    
    Merges ``configs/default.yaml`` with ``config/models/<model_name>.yaml``,
    then resolves ``${VAR}`` path placeholders against the environment.
    A ``.env`` file (project root by default) is loaded first, but real environment
    variables always take precedence over it.
    """
    load_dotenv(dotenv if dotenv else CONFIG_DIR.parent / ".env", override=False)
    
    model_name = model_name or os.environ.get("MODEL")
    if not model_name:
        raise ValueError(
            "No model selected: pass model_name explicitly or set MODEL in .env / shell."
        )
    
    default_path = CONFIG_DIR / "default.yaml"
    model_path = CONFIG_DIR / "models" / f"{model_name}.yaml"
    for path, label in ((default_path, "default"), (model_path, model_name)):
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path} ({label}).")
        
    raw = yaml.safe_load(default_path.read_text())
    raw = _deep_merge(raw, yaml.safe_load(model_path.read_text()))
    raw = _expand_env(raw)
    
    if raw["model"]["name"] != model_name:
        raise ValueError(f"Model name mismatch: asked for '{model_name}', file sayes '{raw['model']['name']}'.")

    return TrainConfig(
        seed=raw["seed"],
        dataset=DatasetConfig(**raw["dataset"]),
        training=TrainingConfig(output_dir=Path(raw["training"]["output_dir"]), **{
            k: v for k, v in raw["training"].items() if k != "output_dir"
        }),
        model=ModelConfig(path=Path(raw["model"]["path"]), ** {
            k: v for k, v in raw["model"].items() if k != "path"
        }),
        lora=LoRASettings(**raw["lora"]),
        quantization=QuantizationConfig(**raw["quantization"]),
    )
