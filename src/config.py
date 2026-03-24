"""
src/config.py
=============
Central configuration loader for every script in this project.

Design
------
- One YAML file (config/default.yaml) is the single source of truth for
  every knob in the system: model architecture, training schedule, loss
  weights, paths, baselines, evaluation.
- Each script calls `load_config()` to get a fully-populated `Namespace`,
  then passes CLI arguments that override individual keys.
- Type coercion and validation happen here so individual scripts stay clean.

Usage
-----
    from src.config import load_config, resolve_device, checkpoint_name

    cfg = load_config()                       # reads config/default.yaml
    cfg = load_config("config/ablation.yaml") # custom experiment file

    device = resolve_device(cfg.misc.device)
    out_path = checkpoint_name(cfg, tag="vqvae")
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# YAML → nested SimpleNamespace
# ---------------------------------------------------------------------------

def _dict_to_ns(d: dict) -> SimpleNamespace:
    """Recursively convert a nested dict to a SimpleNamespace tree."""
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, _dict_to_ns(v) if isinstance(v, dict) else v)
    return ns


def _ns_to_dict(ns: SimpleNamespace) -> dict:
    """Recursively convert a SimpleNamespace tree back to a plain dict."""
    out = {}
    for k, v in vars(ns).items():
        out[k] = _ns_to_dict(v) if isinstance(v, SimpleNamespace) else v
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG = Path(__file__).parent.parent / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    """
    Load a YAML config file and return a nested SimpleNamespace.

    Parameters
    ----------
    path : path to a YAML file.  Defaults to config/default.yaml relative
           to the project root (one level above src/).

    Returns
    -------
    SimpleNamespace with the full config tree, e.g.:
        cfg.model.embedding_dim
        cfg.training.lr
        cfg.paths.models_dir
    """
    cfg_path = Path(path) if path else _DEFAULT_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path}\n"
            f"Create one or pass --config path/to/your.yaml"
        )
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)
    return _dict_to_ns(raw)


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    """
    Add --config to an existing ArgumentParser.

    Call this once per script before any script-specific arguments.
    After parsing, call load_config(args.config) to get the base config,
    then merge CLI overrides on top.
    """
    parser.add_argument(
        "--config",
        default=str(_DEFAULT_CONFIG),
        metavar="PATH",
        help="Path to YAML config file (default: config/default.yaml)",
    )


def merge_cli(cfg: SimpleNamespace, cli_overrides: dict[str, Any]) -> SimpleNamespace:
    """
    Apply a flat dict of CLI overrides onto the config tree.

    Only keys explicitly passed on the CLI (not None) are applied.
    Nested keys are addressed with dot notation: "model.embedding_dim".

    Example
    -------
        cfg = load_config(args.config)
        cfg = merge_cli(cfg, {
            "model.embedding_dim": args.embedding_dim,
            "training.epochs":     args.epochs,
        })
    """
    for dotted_key, value in cli_overrides.items():
        if value is None:
            continue
        parts = dotted_key.split(".")
        node = cfg
        for part in parts[:-1]:
            node = getattr(node, part)
        setattr(node, parts[-1], value)
    return cfg


# ---------------------------------------------------------------------------
# Helpers used by multiple scripts
# ---------------------------------------------------------------------------

def resolve_device(device_str: str) -> str:
    """
    Resolve "auto" to "cuda" or "cpu" based on availability.
    Passes through explicit "cuda" / "cpu" unchanged.
    """
    import torch
    if device_str == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_str


def ensure_output_dirs(cfg: SimpleNamespace) -> None:
    """Create out/models and out/pickles if they do not already exist."""
    os.makedirs(cfg.paths.models_dir,  exist_ok=True)
    os.makedirs(cfg.paths.pickles_dir, exist_ok=True)


def vqvae_checkpoint_name(cfg: SimpleNamespace, tag: str = "") -> str:
    """
    Build a self-describing checkpoint filename for a VQ-VAE run.

    The name encodes every key hyperparameter so the file can be identified
    without inspecting its contents.  Example:
        vqvae_ep120_d128_k512_lp1.0_ll0.5_b0.05_0401_1530.pth
    """
    from datetime import datetime

    m = cfg.model
    t = cfg.training
    ts = datetime.now().strftime("%m%d_%H%M")
    prefix = f"{tag}_" if tag else ""
    name = (
        f"{prefix}ep{t.epochs}"
        f"_d{m.embedding_dim}"
        f"_k{m.num_embeddings}"
        f"_lp{t.lambda_phys}"
        f"_ll{t.lambda_length}"
        f"_b{t.beta_max}"
        f"_{ts}.pth"
    )
    return os.path.join(cfg.paths.models_dir, name)


def baseline_checkpoint_name(
    cfg: SimpleNamespace, model_name: str
) -> str:
    """
    Build a self-describing checkpoint filename for a baseline model.

    Example: out/models/bigru_h128_ep60_0401_1530.pth
    """
    from datetime import datetime

    bcfg = getattr(cfg.baselines, model_name)
    ts = datetime.now().strftime("%m%d_%H%M")
    return os.path.join(
        cfg.paths.models_dir,
        f"{model_name}_h{bcfg.hidden_dim}_ep{bcfg.epochs}_{ts}.pth",
    )