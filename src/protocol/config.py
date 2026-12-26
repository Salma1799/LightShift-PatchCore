"""Lecture de configs/protocol.yaml."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "protocol.yaml"


def load_config(path=None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return cfg


def conditions(cfg: dict) -> list[tuple[str | None, int | None]]:
    """Liste des conditions d'éclairage : (None, None) = éclairage d'origine."""
    out = [(None, None)] if cfg["shifts"].get("include_clean", True) else []
    out += [(s, v) for s in cfg["shifts"]["names"] for v in cfg["shifts"]["severities"]]
    return out


def condition_name(shift, severity) -> str:
    return "clean" if shift is None else f"{shift}_s{severity}"
