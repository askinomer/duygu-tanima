"""Koşu klasöründeki en iyi modelle bir bölmenin kayıt düzeyinde logitlerini üretir (önbellekli)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config, load_config
from .data.manifest import manifest_path, read_manifest
from .device import select_device, select_precision
from .runtime import build_model, load_artifact, run_files, utterance_logits
from .schemes import select


def run_config(run_dir: Path) -> Config:
    cfg_d = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg = load_config(None, cfg_d)
    cfg["name"] = cfg_d.get("name") or run_dir.parent.name
    return cfg


def split_logits(run_dir: Path, split: str, device_pref: str | None = None, refresh: bool = False):
    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    art = load_artifact(run_files(run_dir)["best"])
    df, meta = read_manifest(manifest_path(cfg))
    if meta.get("manifest_sha256") != art["manifest_sha256"]:
        raise RuntimeError("Manifest, modelin eğitildiği manifestle aynı değil; değerlendirme reddedildi.")
    parts, classes, _ = select(df, cfg)
    sub = parts[split]
    if len(sub) == 0:
        raise RuntimeError(f"'{split}' bölmesi bu şemada boş")
    cache = run_dir / "logits" / f"{split}.npz"
    if cache.exists() and not refresh:
        d = np.load(cache, allow_pickle=True)
        if list(d["sample_id"]) == sub.sample_id.tolist():
            return cfg, art, sub, d["logits"], classes
    dev = select_device(device_pref or cfg["backbone"]["device"], False)
    model = build_model(art).to(dev)
    ac, _, _ = select_precision(cfg["training"]["precision"], dev)
    logits = utterance_logits(model, sub, cfg["audio"]["max_window_seconds"], cfg["audio"]["window_hop_seconds"],
                              dev, ac, batch_seconds=160.0 if dev.type == "cuda" else 32.0)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, sample_id=np.array(sub.sample_id.tolist(), dtype=object), logits=logits)
    return cfg, art, sub, logits, classes


def frame(sub: pd.DataFrame, logits: np.ndarray, classes, probs: np.ndarray | None = None) -> pd.DataFrame:
    out = sub[["sample_id", "corpus", "language", "speaker_id", "group_id", "label", "y"]].copy()
    out = out.rename(columns={"y": "y_true"})
    out["y_pred"] = logits.argmax(1)
    out["pred_label"] = [classes[i] for i in out.y_pred]
    for i, c in enumerate(classes):
        out[f"logit_{c}"] = logits[:, i]
        if probs is not None:
            out[f"p_{c}"] = probs[:, i]
    return out
