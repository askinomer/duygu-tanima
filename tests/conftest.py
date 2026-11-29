"""Ortak test düzenekleri: küçük rastgele WavLM gövdesi, sentetik RAVDESS benzeri korpus, config.

Testler gerçek veri ya da 1,2 GB'lık gövde gerektirmez; gerçek veriye dayanan testler veri yoksa atlanır.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

EMO_CODES = {"01": 0, "03": 1, "04": 2, "05": 3, "06": 4, "07": 5}  # neutral happy sad angry fearful disgust


def speechlike(seed: int, f0: float, dur: float = 1.6, sr: int = 16000) -> np.ndarray:
    """Hece zarflı harmonik sinyal + baş/son sessizlik (enerji VAD'si konuşma sayar)."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    env = np.clip(np.sin(2 * np.pi * 3.0 * t) * 0.5 + 0.6, 0, 1)
    x = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
    x = 0.2 * env * x / np.abs(x).max() + 0.002 * rng.standard_normal(n)
    pad = np.zeros(int(0.4 * sr))
    return np.concatenate([pad, x, pad]).astype(np.float32)


@pytest.fixture(scope="session")
def tiny_backbone(tmp_path_factory) -> Path:
    import torch
    from transformers import WavLMConfig, WavLMModel
    torch.manual_seed(0)
    cfg = WavLMConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                      conv_dim=(32, 32), conv_kernel=(10, 3), conv_stride=(5, 2), conv_bias=True,
                      feat_extract_norm="layer", do_stable_layer_norm=True, num_conv_pos_embeddings=16,
                      num_conv_pos_embedding_groups=2, num_buckets=32, max_bucket_distance=50,
                      hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0,
                      layerdrop=0.0, mask_time_prob=0.05, apply_spec_augment=False)
    out = tmp_path_factory.mktemp("tiny_wavlm")
    WavLMModel(cfg).save_pretrained(out)
    return out


@pytest.fixture(scope="session")
def fake_ravdess(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("ravdess")
    for actor in range(1, 25):
        d = root / f"Actor_{actor:02d}"
        d.mkdir()
        for code, k in EMO_CODES.items():
            for rep in (1, 2):
                y = speechlike(actor * 100 + k * 10 + rep, 110 + 45 * k)
                sf.write(d / f"03-01-{code}-01-01-{rep:02d}-{actor:02d}.wav", y, 16000)
        sf.write(d / f"03-01-02-01-01-01-{actor:02d}.wav", speechlike(actor, 300), 16000)  # calm (dışlanır)
        sf.write(d / f"03-02-03-01-01-01-{actor:02d}.wav", speechlike(actor, 200), 16000)  # şarkı (alınmaz)
    return root


def write_cfg(tmp: Path, backbone: Path, ravdess: Path, **over) -> Path:
    cfg = {
        "extends": str(ROOT / "configs" / "v2" / "base.yaml"),
        "profile": over.pop("profile", "testprof"),
        "name": over.pop("name", "t"),
        "paths": {"data_root": str(tmp / "data"), "cache_root": str(tmp / "cache"), "runs_root": str(tmp / "runs"),
                  "manifest_root": str(tmp / "manifests"), "reports_root": str(tmp / "reports")},
        "datasets": {"ravdess_speech": {"enabled": True, "local_path": str(ravdess)}},
        "backbone": {"path": str(backbone), "device": "cpu", "require_accelerator": False},
        "audio": {"vad": "energy", "min_speech_seconds": 0.5, "min_speech_seconds_train": 0.3},
        "features": {"mode": "pooled_cache", "pooled_cache_for_training": True, "storage_dtype": "float32",
                     "train_augment_copies": 0},
        "training": {"mode": "frozen", "seeds": [7], "max_epochs": 3, "patience": 5, "effective_batch_size": 16,
                     "microbatch_size": 16, "num_workers": 0, "precision": "fp32", "hidden": 16},
    }
    for k, v in over.items():
        cfg.setdefault(k, {}).update(v) if isinstance(v, dict) else cfg.__setitem__(k, v)
    p = tmp / f"cfg_{cfg['name']}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


@pytest.fixture(scope="session")
def prepared(tmp_path_factory, tiny_backbone, fake_ravdess):
    from ser.config import load_config
    from ser.data.prepare import prepare
    tmp = tmp_path_factory.mktemp("work")
    p = write_cfg(tmp, tiny_backbone, fake_ravdess)
    cfg = load_config(p)
    prepare(cfg, workers=0)
    return tmp, p
