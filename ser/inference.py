"""Tek kayıt için uçtan uca tahmin: ortak AudioProcessor -> pencereler -> model -> (kalibrasyon) -> karar.

Durumlar: ok | uncertain | no_speech | too_little_speech | too_short | too_long | silent | invalid.
Konuşma yoksa ya da yetersizse model ÇALIŞTIRILMAZ (duygu uydurulmaz). Kalibrasyon yoksa skorlar
"model skoru" olarak etiketlenir, olasılık diye sunulmaz.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .audio import STATUS_TEXT, AudioProcessor, normalize
from .labels import CLASSES, TR_NAMES
from .metrics import softmax, uncertainty_score
from .runtime import build_model, load_artifact, load_calibration, run_files, window_logits

ROOT = Path(__file__).resolve().parents[1]


class BasePredictor:
    kind = "base"

    def __init__(self, model, classes, audio_cfg: dict, device, calibration: dict | None, info: dict):
        self.model = model.to(device).eval()
        self.classes = list(classes)
        self.ap = AudioProcessor(**audio_cfg)
        self.device = device
        self.cal = calibration
        self.info = info

    def model_input(self, y_trimmed: np.ndarray, raw16: np.ndarray | None) -> np.ndarray:
        return y_trimmed

    def analyze(self, source, sr: int | None = None, max_bytes: int | None = None) -> dict:
        t0 = time.time()
        y, rep = self.ap.process(source, sr=sr, max_bytes=max_bytes)
        base = {"audio": rep.to_dict(), "duration": rep.duration_s, "used": rep.used_seconds,
                "trim": list(rep.trim_s), "classes": self.classes, "model": self.info, "clipped": False}
        if rep.status != "ok":
            return {**base, "status": rep.status, "message": rep.message, "label": None, "scores": None,
                    "probs": None, "elapsed": round(time.time() - t0, 3)}
        y = self.model_input(y, None)
        bounds = self.ap.window_bounds(len(y))
        waves = [normalize(y[a:b]) for a, b in bounds]
        wl = window_logits(self.model, waves, self.device)
        w = np.array([b - a for a, b in bounds], dtype=np.float64)
        logits = (wl * w[:, None]).sum(0) / w.sum()
        T = self.cal["temperature"] if self.cal else 1.0
        scores = softmax(logits[None], T)[0]
        top = int(scores.argmax())
        status, message = "ok", STATUS_TEXT["ok"]
        if self.cal:
            ab = self.cal["abstain"]
            s = float(uncertainty_score(scores[None], ab["criterion"])[0])
            if s < ab["threshold"]:
                status, message = "uncertain", "Model bu kayıtta yeterince emin değil (Belirsiz)."
        win_preds = softmax(wl, T)
        win_labels = [self.classes[int(i)] for i in win_preds.argmax(1)]
        srt = np.sort(scores)
        return {**base, "status": status, "message": message,
                "label": self.classes[top] if status == "ok" else None, "top": top,
                "top_label": self.classes[top], "label_tr": TR_NAMES.get(self.classes[top], self.classes[top]),
                "scores": [float(v) for v in scores], "probs": [float(v) for v in scores],
                "score_kind": "calibrated_probability" if self.cal else "model_score",
                "margin": float(srt[-1] - srt[-2]),
                "windows": [{"start": round(a / 16000, 2), "end": round(b / 16000, 2), "label": lab,
                             "scores": [round(float(v), 4) for v in p]} for (a, b), lab, p in zip(bounds, win_labels, win_preds)],
                "mixed_windows": len(set(win_labels)) > 1, "elapsed": round(time.time() - t0, 3)}


class Predictor(BasePredictor):
    """Yeni v2 koşusu. Koşu klasörü açıkça verilir; 'en son klasör' otomatik seçilmez."""

    kind = "v2"

    def __init__(self, run_dir: str | Path, device=None, backbone_path=None):
        run_dir = Path(run_dir)
        f = run_files(run_dir)
        if not f["best"].exists():
            raise FileNotFoundError(f"{f['best']} yok; koşu bitmemiş olabilir.")
        art = load_artifact(f["best"])
        dev = device or _auto_device()
        model = build_model(art, backbone_path)
        cal = load_calibration(run_dir)
        audio = dict(art["audio"])
        audio.pop("max_input_seconds", None)
        audio_cfg = {"vad": audio["vad"], "vad_threshold": audio.get("vad_threshold", 0.5),
                     "vad_margin_seconds": audio["vad_margin_seconds"],
                     "min_speech_seconds": audio["min_speech_seconds"], "max_window_seconds": audio["max_window_seconds"],
                     "window_hop_seconds": audio["window_hop_seconds"], "max_input_seconds": art["audio"]["max_input_seconds"]}
        info = {"kind": "v2", "run": str(run_dir), "mode": art["mode"], "seed": art["seed"], "epoch": art["epoch"],
                "calibrated": cal is not None, "preprocessing_hash": art["preprocessing_hash"],
                "val_per_corpus_uar": art["val"]["per_corpus_uar"]}
        super().__init__(model, art["classes"], audio_cfg, dev, cal, info)
        sig = self.ap.signature_hash()
        if art.get("preprocessing_hash") and sig != art["preprocessing_hash"]:
            raise RuntimeError(f"Ön işleme imzası farklı ({sig} != {art['preprocessing_hash']}); örneğin VAD sürümü "
                               "değişmiş. Eğitimdeki ortamla aynı paketleri kurun.")
        self.layer_weights = model.head.layer_weights().tolist()


class LegacyPredictor(BasePredictor):
    """Eski hazır demo başlığı (models/demo_wavlm_wls_common6.pt): v1 ön işleme, kalibrasyonsuz.

    Kalite kapıları (konuşma yok, çok kısa...) yeni AudioProcessor'dan; modele ise eğitimdeki gibi
    librosa top_db=30, frame_length=1024, hop_length=256 ile kırpılmış sinyal verilir.
    """

    kind = "legacy"

    def __init__(self, head_path: str | Path | None = None, backbone_path: str | Path | None = None, device=None):
        from .models import SERModel, load_backbone
        head_path = Path(head_path or ROOT / "models" / "demo_wavlm_wls_common6.pt")
        ck = torch.load(head_path, map_location="cpu", weights_only=False)  # projenin kendi dosyası
        bb = load_backbone(backbone_path or ROOT / "pretrained" / "wavlm-large-hf")
        model = SERModel(bb, len(ck["classes"]), 256, (0.2, 0.3), norm="zscore")
        model.mu.copy_(torch.as_tensor(np.asarray(ck["mu"])[0], dtype=torch.float32))
        model.sd.copy_(torch.as_tensor(np.asarray(ck["sd"])[0], dtype=torch.float32))
        model.head.load_state_dict(ck["state"])
        info = {"kind": "legacy", "head": str(head_path.name), "calibrated": False,
                "note": "Eski demo modeli (RAVDESS+EmoDB, v1 ön işleme). Ayrı test kümesi yok; skorlar kalibre değil."}
        super().__init__(model, ck["classes"], {"vad": "auto", "min_speech_seconds": 0.5}, device or _auto_device(),
                         None, info)
        self.layer_weights = model.head.layer_weights().tolist()

    def model_input(self, y_trimmed, raw16=None):
        import librosa
        yt, _ = librosa.effects.trim(y_trimmed, top_db=30, frame_length=1024, hop_length=256)
        return yt if len(yt) >= 8000 else y_trimmed


def _auto_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")  # tek kayıt için CPU yeterli ve öngörülebilir
