from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None  # type: ignore[assignment]


def load_config_section(config_path: str | None, section: str) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".toml":
        if tomllib is None:
            raise RuntimeError("TOML config requires Python 3.11+")
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"unsupported config format: {path.suffix}; use .toml or .json")
    if not isinstance(payload, dict):
        raise ValueError("config root must be a table/object")
    section_payload = payload.get(section, {})
    if section_payload is None:
        return {}
    if not isinstance(section_payload, dict):
        raise ValueError(f"config section [{section}] must be a table/object")
    return dict(section_payload)


def preparse_config(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None, help="Path to .toml or .json run config")
    args, _unknown = parser.parse_known_args(argv)
    return args
