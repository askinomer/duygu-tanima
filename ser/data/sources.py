"""data_sources.yaml okuma ve etkin erişim durumu."""
from __future__ import annotations

from pathlib import Path

import yaml

from ..config import project_root


def sources_file(path: Path | None = None) -> Path:
    return Path(path) if path else project_root() / "data_sources.yaml"


def load_sources(path: Path | None = None) -> dict:
    with open(sources_file(path), encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("sources", {})


def effective_status(cfg, sources: dict) -> list[dict]:
    from .adapters import REGISTRY, get_adapter
    out = []
    for key, entry in sources.items():
        enabled = bool((cfg["datasets"].get(key) or {}).get("enabled", False))
        merged = dict(entry)
        merged.update(cfg["datasets"].get(key) or {})
        if key in REGISTRY:
            st, detail = get_adapter(key, merged, cfg.path("data_root")).status()
        else:
            st, detail = entry.get("access_status", "not_selected"), "importer yok"
        out.append({"source": key, "enabled_in_profile": enabled, "required": bool(merged.get("required")),
                    "declared": entry.get("access_status"), "effective": st, "detail": detail,
                    "license": entry.get("license"), "url": entry.get("official_url")})
    return out
