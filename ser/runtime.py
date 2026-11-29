"""Model artefaktı (best.pt) yükleme ve dalga formundan kayıt düzeyinde logit üretimi.

Artefakt içeriği: sınıflar, mod, katmanlar, normalizasyon (dondurulmuşta mu/sd), başlık ya da
eğitilen gövde ağırlıkları (yalnız değişen parametreler), gövde yolu + ağırlık özeti, ön işleme
imzası/özeti, manifest özeti, config özeti, tohum, epoch ve doğrulama metrikleri.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio import SR, normalize, read_pcm
from .config import resolve_path
from .datasets import aggregate_windows, eval_windows
from .models import SERModel, backbone_checksum, load_backbone

FORMAT = "ser-v2-model"


class BackboneMismatch(RuntimeError):
    pass


def load_artifact(path: str | Path) -> dict:
    art = torch.load(path, map_location="cpu", weights_only=False)  # kendi ürettiğimiz dosya
    if art.get("format") != FORMAT:
        raise ValueError(f"{path} bir ser-v2 model artefaktı değil")
    return art


def build_model(art: dict, backbone_path: str | Path | None = None, verify: bool = True) -> SERModel:
    bb_path = resolve_path(backbone_path or art["backbone"]["path"])
    if verify:
        got = backbone_checksum(bb_path)["weights_sha256"]
        want = art["backbone"]["checksum"]["weights_sha256"]
        if got != want:
            raise BackboneMismatch(f"Gövde ağırlıkları farklı ({got[:12]} != {want[:12]}). Başlık başka bir gövdeyle "
                                   "eğitildi; mu/sd ya da başlık taşınamaz. Doğru gövde: python src/convert_wavlm.py --download")
    bb = load_backbone(bb_path)
    model = SERModel(bb, len(art["classes"]), art["hidden"], tuple(art["dropout"]), norm=art["norm"],
                     layers=art["layers"])
    if art["norm"] == "zscore":
        model.mu.copy_(torch.as_tensor(np.asarray(art["mu"]), dtype=torch.float32))
        model.sd.copy_(torch.as_tensor(np.asarray(art["sd"]), dtype=torch.float32))
    if art.get("head_state") is not None:
        model.head.load_state_dict(art["head_state"])
    if art.get("model_delta") is not None:
        missing = set(art["model_delta"]) - set(model.state_dict())
        if missing:
            raise ValueError(f"artefakttaki parametreler modelde yok: {sorted(missing)[:5]}")
        model.load_state_dict(art["model_delta"], strict=False)
    return model.eval()


@torch.inference_mode()
def window_logits(model: SERModel, waves: list[np.ndarray], device, autocast_dtype=None,
                  batch_seconds: float = 64.0) -> np.ndarray:
    """Normalize edilmiş pencereler -> logitler. Uzunluğa göre sıralı, toplam süre bütçeli toplu işlem."""
    order = np.argsort([len(w) for w in waves])
    out = np.zeros((len(waves), model.head.net[-1].out_features), dtype=np.float32)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and len(waves[order[j]]) * (j - i + 1) / SR <= batch_seconds:
            j += 1
        idx = order[i:j]
        n = max(len(waves[k]) for k in idx)
        x = torch.zeros(len(idx), n)
        m = torch.zeros(len(idx), n, dtype=torch.long)
        for r, k in enumerate(idx):
            x[r, :len(waves[k])] = torch.from_numpy(waves[k])
            m[r, :len(waves[k])] = 1
        x, m = x.to(device), m.to(device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            z = model(x, m if len(idx) > 1 else None)
        out[idx] = z.float().cpu().numpy()
        i = j
    return out


def utterance_logits(model: SERModel, df: pd.DataFrame, win_s: float, hop_s: float, device,
                     autocast_dtype=None, batch_seconds: float = 64.0) -> np.ndarray:
    wins = eval_windows(df, win_s, hop_s)
    paths = df.audio_path.tolist()
    logits = []
    chunk = 512
    for c in range(0, len(wins), chunk):
        part = wins.iloc[c:c + chunk]
        waves = [normalize(read_pcm(Path(paths[u]))[a:b]) for u, a, b in part.itertuples(index=False)]
        logits.append(window_logits(model, waves, device, autocast_dtype, batch_seconds))
    wl = np.concatenate(logits) if logits else np.zeros((0, model.head.net[-1].out_features))
    return aggregate_windows(wl, wins, len(df))


def run_files(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    return {"best": run_dir / "checkpoints" / "best.pt", "calibration": run_dir / "calibration.json",
            "config": run_dir / "config.yaml", "status": run_dir / "status.json"}


def load_calibration(run_dir: Path) -> dict | None:
    p = run_files(run_dir)["calibration"]
    return json.loads(p.read_text()) if p.exists() else None
