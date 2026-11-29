"""v2 manifest şeması. Eski data/metadata.csv ve splits/splits.csv'ye dokunulmaz."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

REQUIRED = [
    "sample_id", "corpus", "corpus_version", "language", "speaker_id", "group_id",
    "source_recording_id", "session_id", "source_path", "channel", "start_s", "end_s",
    "sample_rate", "duration_s", "original_label", "canonical_label", "label_policy",
    "annotation_confidence", "naturalness", "intended_label", "perceived_label",
    "split", "fold", "source_sha256", "canonical_pcm_sha256", "duplicate_group_id",
    "exclusion_reason", "license_id",
]
EXTRA = [
    "gender", "provider_split", "subset", "audio_path", "speech_seconds", "used_seconds",
    "quality_flags", "preprocessing_hash", "label_source",
]
COLUMNS = REQUIRED + EXTRA
SPLITS = ("train", "val", "calib", "test")


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def empty_row() -> dict:
    return {c: None for c in COLUMNS}


def write_manifest(df: pd.DataFrame, path: Path, meta: dict) -> dict:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"manifest eksik sütunlar: {missing}")
    if df.sample_id.duplicated().any():
        dup = df.sample_id[df.sample_id.duplicated()].head().tolist()
        raise ValueError(f"tekil olmayan sample_id: {dup}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df[[c for c in COLUMNS if c in df.columns]].to_csv(tmp, index=False)
    tmp.replace(path)
    meta = dict(meta, manifest_sha256=file_sha256(path), n_rows=int(len(df)))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
    return meta


def read_manifest(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, dtype={"speaker_id": str, "group_id": str, "session_id": str, "fold": str,
                                  "source_recording_id": str, "duplicate_group_id": str})
    meta_p = path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    if meta.get("manifest_sha256") and meta["manifest_sha256"] != file_sha256(path):
        raise ValueError(f"{path} meta.json'daki özetle uyuşmuyor; manifest elle değiştirilmiş olabilir.")
    return df, meta


def manifest_path(cfg) -> Path:
    return cfg.path("manifest_root") / cfg["profile"] / "manifest.csv"
