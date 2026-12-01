"""Load config.yaml and apply command-line overrides."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

DEFAULT_CONFIG = Path("config.yaml")


def _parse_value(text: str) -> Any:
    """Parse an override value with YAML rules (numbers, lists, null, booleans)."""
    return yaml.safe_load(text)


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides to a nested config dict."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like section.key=value, got: {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = cfg
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = _parse_value(raw)
    return cfg


def load_config(path: Optional[Path | str] = None, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    return apply_overrides(cfg, overrides)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to config.yaml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a config value (repeatable), e.g. --set intensity.threshold=0.05",
    )


def config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    return load_config(args.config, args.overrides)
