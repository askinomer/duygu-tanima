"""Dondurulmuş gövde için havuzlanmış katman özellikleri: diske memmap, kaldığı yerden devam.

Her giriş = (kayıt, varyant, pencere). Varyant 'clean' ya da yalnız eğitim kayıtları için
'aug1..augK'. Depo anahtarı gövde ağırlık özeti + ön işleme özeti + manifest özeti + seçilen
kayıtlar + artırma ayarlarından türetilir; anahtar uyuşmazsa yükleme REDDEDİLİR (ör. 200 kayıtlık
pilot önbellek tam eğitimde kullanılamaz, eksik satırlar NaN ile eğitilemez).

    python -m ser.features --config configs/v2/open_baseline.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio import SR, normalize, read_pcm
from .augment import Augmenter
from .config import load_config, parse_overrides
from .data.manifest import manifest_path, read_manifest
from .datasets import window_bounds
from .device import select_device
from .models import backbone_checksum, load_backbone, masked_mean_std
from .schemes import select


class CacheMismatch(RuntimeError):
    pass


def store_key(cfg, manifest_meta: dict, sample_ids: list[str], bb_sum: dict,
              aug_ids: list[str] | None = None) -> tuple[str, dict]:
    """Depo anahtarı. Giriş listesi bölmeden bağımsızdır (k-katlı şemalarda katlar aynı depoyu
    paylaşır); yalnız artırılmış kopyalar eğitim kümesine bağlı olduğundan onların kimlikleri anahtara girer."""
    spec = {
        "backbone_weights_sha256": bb_sum["weights_sha256"],
        "preprocessing_hash": manifest_meta.get("preprocessing_hash"),
        "manifest_sha256": manifest_meta.get("manifest_sha256"),
        "samples_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "n_samples": len(sample_ids),
        "window": [cfg["audio"]["max_window_seconds"], cfg["audio"]["window_hop_seconds"]],
        "augment_copies": int(cfg["features"].get("train_augment_copies", 0)),
        "augmented_ids_sha256": hashlib.sha256("\n".join(aug_ids or []).encode()).hexdigest() if aug_ids else None,
        "augment": cfg["augment"] if cfg["features"].get("train_augment_copies", 0) else None,
        "storage_dtype": cfg["features"].get("storage_dtype", "float16"),
        "seed": cfg["seed"],
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16], spec


def aug_ids_of(parts, cfg) -> list[str]:
    return sorted(parts["train"].sample_id) if int(cfg["features"].get("train_augment_copies", 0)) else []


def build_entries(parts: dict[str, pd.DataFrame], cfg) -> pd.DataFrame:
    """Bölmeden bağımsız, sample_id'ye göre sıralı giriş tablosu (artırılmış kopyalar yalnız eğitim)."""
    win, hop = cfg["audio"]["max_window_seconds"], cfg["audio"]["window_hop_seconds"]
    k_aug = int(cfg["features"].get("train_augment_copies", 0))
    aug = set(aug_ids_of(parts, cfg))
    allrows = pd.concat(list(parts.values())).drop_duplicates("sample_id").sort_values("sample_id")
    rows = []
    for r in allrows.itertuples():
        n = int(round(float(r.used_seconds) * SR))
        variants = ["clean"] + ([f"aug{j}" for j in range(1, k_aug + 1)] if r.sample_id in aug else [])
        for v in variants:
            for a, b in window_bounds(n, win, hop):
                rows.append((r.sample_id, v, a, b, r.audio_path))
    return pd.DataFrame(rows, columns=["sample_id", "variant", "a", "b", "audio_path"])


class FeatureStore:
    def __init__(self, root: Path):
        self.root = root
        self.meta = json.loads((root / "meta.json").read_text())
        self.index = pd.read_csv(root / "index.csv")
        self.feats = np.load(root / "feats.npy", mmap_mode="r")
        self.done = np.load(root / "done.npy")

    @classmethod
    def open(cls, root: Path, expected_key: str) -> "FeatureStore":
        mp = root / "meta.json"
        if not mp.exists():
            raise CacheMismatch(f"özellik deposu yok: {root}. Önce: python -m ser.features --config ...")
        meta = json.loads(mp.read_text())
        if meta.get("key") != expected_key:
            raise CacheMismatch(f"özellik deposu anahtarı uyuşmuyor ({meta.get('key')} != {expected_key}); "
                                "farklı manifest/gövde/ön işleme ile üretilmiş.")
        st = cls(root)
        if not st.done.all():
            raise CacheMismatch(f"özellik deposu eksik: {int((~st.done).sum())} giriş hesaplanmamış. "
                                "python -m ser.features ile tamamlayın.")
        return st


def _augment_wave(y: np.ndarray, aug: Augmenter, seed: int, sample_id: str, variant: str) -> np.ndarray:
    h = int(hashlib.sha1(f"{sample_id}|{variant}".encode()).hexdigest()[:8], 16)
    return aug(y, np.random.default_rng([seed, h]))[0]


def extract(cfg, *, batch_seconds: float | None = None, device_pref: str | None = None) -> Path:
    df, meta = read_manifest(manifest_path(cfg))
    parts, classes, _ = select(df, cfg)
    if cfg["training"].get("limit"):
        raise ValueError("Ana eğitim config'inde training.limit null olmalı; duman testi ayrı profil kullanır.")
    ids = sorted(set().union(*[set(p.sample_id) for p in parts.values()]))
    bb_path = cfg.path("backbone")
    bb_sum = backbone_checksum(bb_path)
    key, spec = store_key(cfg, meta, ids, bb_sum, aug_ids_of(parts, cfg))
    root = cfg.path("cache_root") / "features" / key
    root.mkdir(parents=True, exist_ok=True)
    entries = build_entries(parts, cfg)
    if (root / "index.csv").exists():
        old = pd.read_csv(root / "index.csv")
        if len(old) != len(entries) or not (old.sample_id.values == entries.sample_id.values).all():
            raise CacheMismatch(f"{root} içindeki giriş listesi farklı; klasörü silip yeniden üretin.")
    else:
        entries.to_csv(root / "index.csv", index=False)
    dev = select_device(device_pref or cfg["backbone"]["device"], cfg["backbone"]["require_accelerator"])
    model = load_backbone(bb_path).to(dev).eval()
    L, D = model.config.num_hidden_layers + 1, 2 * model.config.hidden_size
    dtype = np.float16 if cfg["features"].get("storage_dtype", "float16") == "float16" else np.float32
    fp = root / "feats.npy"
    feats = np.lib.format.open_memmap(fp, mode="r+" if fp.exists() else "w+", dtype=dtype, shape=(len(entries), L, D))
    done_p = root / "done.npy"
    done = np.load(done_p) if done_p.exists() else np.zeros(len(entries), dtype=bool)
    (root / "meta.json").write_text(json.dumps({"key": key, "spec": spec, "backbone": bb_sum, "classes": classes,
                                                "layers": L, "dim": D, "n_entries": len(entries),
                                                "device": str(dev)}, indent=2, default=str))
    aug = Augmenter(cfg["augment"]) if cfg["features"].get("train_augment_copies", 0) else None
    budget = batch_seconds or (160.0 if dev.type == "cuda" else 8.0)
    todo = np.where(~done)[0]
    order = todo[np.argsort((entries.b - entries.a).to_numpy()[todo], kind="stable")]
    print(f"[özellik] {len(entries)} giriş, {len(todo)} kaldı; cihaz {dev}; depo {root}")
    t0, n_done, last_save = time.time(), 0, time.time()
    wave_cache: dict[tuple, np.ndarray] = {}

    def load(j):
        e = entries.iloc[j]
        k = (e.sample_id, e.variant)
        if k not in wave_cache:
            if len(wave_cache) > 64:
                wave_cache.clear()
            y = read_pcm(Path(e.audio_path))
            if e.variant != "clean":
                y = _augment_wave(y, aug, cfg["seed"], e.sample_id, e.variant)
            wave_cache[k] = y
        y = wave_cache[k]
        return normalize(y[e.a:min(e.b, len(y))] if e.variant == "clean" else _win_aug(y, e))

    i = 0
    with torch.inference_mode():
        while i < len(order):
            batch = [order[i]]
            longest = entries.b[order[i]] - entries.a[order[i]]
            while i + len(batch) < len(order):
                nxt = order[i + len(batch)]
                ln = max(longest, entries.b[nxt] - entries.a[nxt])
                if ln * (len(batch) + 1) / SR > budget:
                    break
                batch.append(nxt)
                longest = ln
            waves = [load(j) for j in batch]
            n = max(len(w) for w in waves)
            x = torch.zeros(len(waves), n)
            m = torch.zeros(len(waves), n, dtype=torch.long)
            for r, w in enumerate(waves):
                x[r, :len(w)] = torch.from_numpy(w)
                m[r, :len(w)] = 1
            x, m = x.to(dev), m.to(dev)
            am = m if len(batch) > 1 else None
            out = model(x, attention_mask=am, output_hidden_states=True)
            hs = torch.stack(out.hidden_states, 0).float()
            fm = model._get_feature_vector_attention_mask(hs.shape[2], m).bool() if am is not None else None
            pooled = masked_mean_std(hs, fm).cpu().numpy()
            if not np.isfinite(pooled).all() or (dtype == np.float16 and np.abs(pooled).max() > 6e4):
                raise FloatingPointError("özelliklerde sonlu olmayan değer ya da float16 taşması")
            feats[batch] = pooled.astype(dtype)
            done[batch] = True
            i += len(batch)
            n_done += len(batch)
            if time.time() - last_save > 60 or i >= len(order):
                feats.flush()
                np.save(done_p, done)
                last_save = time.time()
                el = time.time() - t0
                print(f"  {int(done.sum())}/{len(entries)}  {n_done / el:.1f} giriş/sn, "
                      f"ETA {(len(order) - i) / max(n_done / el, 1e-9) / 60:.1f} dk", flush=True)
    feats.flush()
    np.save(done_p, done)
    return root


def _win_aug(y: np.ndarray, e) -> np.ndarray:
    """Artırılmış dalganın uzunluğu (hız) değişebilir; pencere oransal olarak eşlenir."""
    a, b = int(e.a), int(e.b)
    return y[a:min(b, len(y))] if b <= len(y) else y[max(0, len(y) - (b - a)):]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.features")
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-seconds", type=float, default=None, help="toplu işlemde toplam ses süresi")
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    print(extract(cfg, batch_seconds=a.batch_seconds, device_pref=a.device))


if __name__ == "__main__":
    main()
