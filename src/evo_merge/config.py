"""Experiment YAML configuration schema and strict validation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EvoMergeConfig:
    run_name: str
    fast_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    slow_model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    base_model_name: str = "Qwen/Qwen2.5-1.5B"
    num_layers: int = 28
    num_layer_blocks: int = 7
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    calib_pool_size: int = 120
    fitness_subset_size: int = 40
    eval_test_size: int = 200
    max_new_tokens: int = 768
    eval_batch_size: int = 16
    temperature: float = 0.0
    pop_size: int = 8
    generations: int = 4
    crossover_prob: float = 0.85
    mutation_prob: float = 0.25
    ties_density: float = 0.5
    dare_drop_rate: float = 0.3
    seed: int = 42
    save_best_model: bool = False
    output_dir: str = "outputs"
    results_dir: str = "results"


_KNOWN_KEYS = frozenset(f.name for f in fields(EvoMergeConfig))
_INT_FIELDS = (
    "num_layers",
    "num_layer_blocks",
    "calib_pool_size",
    "fitness_subset_size",
    "eval_test_size",
    "max_new_tokens",
    "eval_batch_size",
    "pop_size",
    "generations",
)


def validate_config(cfg: EvoMergeConfig) -> None:
    if not isinstance(cfg.run_name, str) or not cfg.run_name.strip():
        raise ValueError("run_name must be non-empty.")
    for name in ("fast_model_name", "slow_model_name", "base_model_name", "dataset_name", "dataset_config"):
        val = getattr(cfg, name)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must be non-empty string.")
    for name in _INT_FIELDS:
        val = getattr(cfg, name)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be positive int, got {val!r}")
    if cfg.num_layer_blocks > cfg.num_layers:
        raise ValueError("num_layer_blocks cannot exceed num_layers.")
    if cfg.fitness_subset_size > cfg.calib_pool_size:
        raise ValueError("fitness_subset_size cannot exceed calib_pool_size.")
    if cfg.pop_size < 2:
        raise ValueError("pop_size must be >= 2 for NSGA-II tournament selection.")
    for name in ("crossover_prob", "mutation_prob", "ties_density"):
        val = float(getattr(cfg, name))
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val!r}")
    if not (0.0 <= float(cfg.dare_drop_rate) < 1.0):
        raise ValueError(f"dare_drop_rate must be in [0, 1), got {cfg.dare_drop_rate!r}")
    if not math.isfinite(float(cfg.temperature)) or float(cfg.temperature) < 0.0:
        raise ValueError(f"temperature must be finite >= 0, got {cfg.temperature!r}")


def load_config(path: str | Path) -> EvoMergeConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    unknown = sorted(set(raw) - _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"Unknown config key(s): {unknown}")
    cfg = EvoMergeConfig(**raw)
    validate_config(cfg)
    return cfg


def config_to_dict(cfg: EvoMergeConfig) -> dict[str, Any]:
    return asdict(cfg)
