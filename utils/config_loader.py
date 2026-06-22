"""
Loads settings.yaml and system_prompts.yaml into typed, cached singletons.
All other modules should import `get_settings()` / `get_prompts()` rather
than reading YAML files directly.
"""
from __future__ import annotations

import os
import functools
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

load_dotenv()

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


def _load_yaml(filename: str) -> Dict[str, Any]:
    path = CONFIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _expand_env_vars(value: Any) -> Any:
    """Recursively replace ${VAR_NAME} placeholders with environment values."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        # Return "" rather than the raw placeholder when the env var is
        # unset, so callers can safely do `get(...) or <default>`.
        return os.environ.get(value[2:-1], "")
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    return value


@functools.lru_cache(maxsize=1)
def get_settings() -> Dict[str, Any]:
    """Return the full settings.yaml content as a dict (cached)."""
    return _expand_env_vars(_load_yaml("settings.yaml"))


@functools.lru_cache(maxsize=1)
def get_prompts() -> Dict[str, Any]:
    """Return the full system_prompts.yaml content as a dict (cached)."""
    return _load_yaml("system_prompts.yaml")


def get(path: str, default: Any = None) -> Any:
    """
    Dotted-path lookup into settings, e.g. get('retrieval.top_k').
    Returns `default` if any key in the path is missing.
    """
    node: Any = get_settings()
    for key in path.split("."):
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return default
    return node


def reload_settings() -> None:
    """Clear cached config — call after an admin config update."""
    get_settings.cache_clear()
    get_prompts.cache_clear()
