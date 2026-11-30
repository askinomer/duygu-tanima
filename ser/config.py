"""YAML config yükleme, kalıtım (`extends`), ortam değişkenleri ve yol çözümü.

Yollar kaynak koda gömülmez. Öncelik sırası (yüksekten düşüğe):
  1. Ortam değişkeni: SER_PROJECT_ROOT, SER_DATA_ROOT, SER_CACHE_ROOT, SER_RUNS_ROOT,
     SER_BACKBONE_PATH, SER_MANIFEST_ROOT
  2. Config dosyasındaki `paths.*` ve `backbone.path`
  3. Varsayılanlar (proje köküne göre)
Göreli yollar proje köküne göre çözülür.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT_DEFAULT = Path(__file__).resolve().parents[1]

DEFAULTS: dict[str, Any] = {
    "schema_version": 2,
    "profile": "open_baseline",
    "seed": 42,
    "languages": ["en", "de"],
    "classes": ["neutral", "happy", "sad", "angry", "fearful", "disgust"],
    "paths": {
        "data_root": "./data_external",
        "cache_root": "./cache/v2",
        "runs_root": "./runs/v2",
        "manifest_root": "./data/manifests/v2",
        "reports_root": "./reports/v2",
    },
    "datasets": {},
    "backbone": {
        "path": "./pretrained/wavlm-large-hf",
        "expected_source_sha256": "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f",
        "frozen": True,
        "trainable_scope": "none",
        "device": "auto",
        "require_accelerator": False,
        "layerdrop": 0.0,
        "mask_time_prob": 0.0,
        "hf_overrides": {},
    },
    "audio": {
        "sample_rate": 16000,
        "preprocessing_version": "v2",
        "max_window_seconds": 8.0,
        "window_hop_seconds": 4.0,
        "min_speech_seconds": 1.0,
        "vad": "auto",
        "vad_threshold": 0.3,
        "vad_margin_seconds": 0.25,
        "max_input_seconds": 120.0,
    },
    "split": {
        "scheme": "deploy",
        "corpora": None,
        "label_space": "common6",
    },
    "features": {
        "mode": "on_the_fly_waveform",
        "pooled_cache_for_training": False,
        "storage_dtype": "float16",
        "train_augment_copies": 0,
        "layers": "all",
    },
    "augment": {
        "enabled": False,
        "noise_dir": None,
        "snr_db": [0, 20],
        "p_noise": 0.6,
        "p_reverb": 0.3,
        "p_gain": 0.5,
        "p_codec": 0.2,
        "p_speed": 0.3,
        "speed_range": [0.9, 1.1],
    },
    "training": {
        "limit": None,
        "mode": "frozen",
        "seeds": [42, 123, 2026],
        "effective_batch_size": 32,
        "microbatch_size": "auto",
        "precision": "auto",
        "gradient_checkpointing": False,
        "backbone_learning_rate": 1.0e-5,
        "head_learning_rate": 1.0e-3,
        "layerwise_lr_decay": 1.0,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "max_epochs": 100,
        "patience": 10,
        "grad_clip": 1.0,
        "hidden": 256,
        "dropout": [0.2, 0.3],
        "sampling": "source_balanced",
        "source_temperature": 0.5,
        "class_weight": "clipped",
        "class_weight_clip": 3.0,
        "epoch_size": None,
        "num_workers": "auto",
        "checkpoint_every_steps": 1000,
        "selection_metric": "validation_macro_uar_by_corpus",
        "resume": True,
        "keep_last_checkpoint": False,
    },
    "calibration": {
        "method": "temperature",
        "abstain_criterion": "max_prob",
        "target_coverage": 0.85,
        "ece_bins": 15,
    },
}

ENV_PATHS = {
    "SER_DATA_ROOT": ("paths", "data_root"),
    "SER_CACHE_ROOT": ("paths", "cache_root"),
    "SER_RUNS_ROOT": ("paths", "runs_root"),
    "SER_MANIFEST_ROOT": ("paths", "manifest_root"),
    "SER_REPORTS_ROOT": ("paths", "reports_root"),
    "SER_BACKBONE_PATH": ("backbone", "path"),
}


def project_root() -> Path:
    env = os.environ.get("SER_PROJECT_ROOT")
    return Path(env).expanduser().resolve() if env else PROJECT_ROOT_DEFAULT


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path, seen: tuple = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config kalıtımında döngü: {path}")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    parents = raw.pop("extends", None)
    if parents is None:
        return raw
    merged: dict = {}
    for p in [parents] if isinstance(parents, str) else parents:
        merged = deep_merge(merged, _read_yaml((path.parent / p), seen + (path,)))
    return deep_merge(merged, raw)


def resolve_path(p: str | os.PathLike | None, root: Path | None = None) -> Path | None:
    if p is None:
        return None
    p = Path(os.path.expandvars(str(p))).expanduser()
    return p if p.is_absolute() else ((root or project_root()) / p).resolve()


class Config(dict):
    """dict + kolay erişim. `cfg.path("cache_root")` mutlak Path döndürür."""

    source: Path | None = None

    def path(self, key: str) -> Path:
        if key == "backbone":
            return resolve_path(self["backbone"]["path"])
        return resolve_path(self["paths"][key])

    @property
    def name(self) -> str:
        return self.get("name") or (self.source.stem if self.source else self["profile"])

    def hash(self, *, exclude: tuple[str, ...] = ("training.resume",)) -> str:
        """Eğitimi etkileyen içerik özeti (resume gibi çalıştırma bayrakları hariç)."""
        d = copy.deepcopy(dict(self))
        for dotted in exclude:
            node = d
            *head, last = dotted.split(".")
            for h in head:
                node = node.get(h, {})
            node.pop(last, None)
        blob = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def to_yaml(self) -> str:
        return yaml.safe_dump(dict(self), sort_keys=False, allow_unicode=True)


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> Config:
    data = deep_merge(DEFAULTS, _read_yaml(Path(path)) if path else {})
    data = deep_merge(data, overrides or {})
    for env, (sec, key) in ENV_PATHS.items():
        if os.environ.get(env):
            data[sec][key] = os.environ[env]
    if data.get("schema_version") != 2:
        raise ValueError("Bu hat schema_version: 2 config bekliyor.")
    classes = data["classes"]
    if classes != DEFAULTS["classes"] and data["split"].get("label_space") == "common6":
        raise ValueError("Ana sınıf sırası değişmez: neutral, happy, sad, angry, fearful, disgust")
    cfg = Config(data)
    cfg.source = Path(path).resolve() if path else None
    return cfg


def parse_overrides(items: list[str] | None) -> dict:
    """`--set training.max_epochs=3 split.scheme=kfold` -> iç içe dict (değerler YAML olarak okunur)."""
    out: dict = {}
    for it in items or []:
        key, _, val = it.partition("=")
        node = out
        *head, last = key.strip().split(".")
        for h in head:
            node = node.setdefault(h, {})
        node[last] = yaml.safe_load(val)
    return out
