"""Konuşma varlığı tespiti (VAD).

Öncelik Silero VAD (pip paketi `silero-vad`, model dosyası pakete gömülü; çalışma anında
internetten indirme yapılmaz). Paket yoksa basit enerji tabanlı yedek kullanılır. Hangisinin
kullanıldığı ön işleme imzasına yazılır; eğitim ve çıkarımın aynı VAD ile yapıldığı bu imzayla
denetlenir. VAD yalnız konuşma varlığı içindir; müzik/gürültü saldırılarını tek başına çözmez.
"""
from __future__ import annotations

import hashlib
import threading
from importlib import metadata
from pathlib import Path

import numpy as np

SR = 16000


class EnergyVAD:
    """Yedek: 30 ms çerçeve RMS'i, tepe değere ve gürültü tabanına göre göreli eşik."""

    name = "energy-v1"

    def __init__(self, rel_db: float = 35.0, abs_db: float = -55.0, min_speech_s: float = 0.25,
                 min_silence_s: float = 0.15):
        self.rel_db, self.abs_db = rel_db, abs_db
        self.min_speech_s, self.min_silence_s = min_speech_s, min_silence_s

    def signature(self) -> dict:
        return {"backend": self.name, "rel_db": self.rel_db, "abs_db": self.abs_db,
                "min_speech_s": self.min_speech_s, "min_silence_s": self.min_silence_s}

    def segments(self, y: np.ndarray, sr: int = SR) -> list[tuple[float, float]]:
        hop = int(0.010 * sr)
        win = int(0.030 * sr)
        if len(y) < win:
            return []
        n = 1 + (len(y) - win) // hop
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        rms = np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12)
        db = 20 * np.log10(rms)
        floor = np.percentile(db, 10)
        thr = max(db.max() - self.rel_db, self.abs_db, floor + 6.0)
        active = db > thr
        return _runs_to_segments(active, hop / sr, win / sr, self.min_speech_s, self.min_silence_s)


class SileroVAD:
    name = "silero"

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 250, min_silence_ms: int = 150):
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
        self._torch = torch
        self._get = get_speech_timestamps
        self.model = load_silero_vad(onnx=False)
        self.threshold, self.min_speech_ms, self.min_silence_ms = threshold, min_speech_ms, min_silence_ms
        self._lock = threading.Lock()  # model durumludur
        self.version = metadata.version("silero-vad")
        self.model_sha256 = _silero_model_sha()

    def signature(self) -> dict:
        return {"backend": self.name, "version": self.version, "model_sha256": self.model_sha256,
                "threshold": self.threshold, "min_speech_ms": self.min_speech_ms,
                "min_silence_ms": self.min_silence_ms}

    def segments(self, y: np.ndarray, sr: int = SR) -> list[tuple[float, float]]:
        assert sr == SR
        with self._lock, self._torch.inference_mode():
            ts = self._get(self._torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), self.model,
                           sampling_rate=sr, threshold=self.threshold,
                           min_speech_duration_ms=self.min_speech_ms,
                           min_silence_duration_ms=self.min_silence_ms, return_seconds=False)
            self.model.reset_states()
        return [(t["start"] / sr, t["end"] / sr) for t in ts]


def _silero_model_sha() -> str | None:
    try:
        import silero_vad
        p = Path(silero_vad.__file__).parent / "data" / "silero_vad.jit"
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def _runs_to_segments(active, hop_s, win_s, min_speech_s, min_silence_s):
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start * hop_s, (i - 1) * hop_s + win_s])
            start = None
    if start is not None:
        segs.append([start * hop_s, (len(active) - 1) * hop_s + win_s])
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_silence_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_speech_s]


_CACHE: dict[str, object] = {}


def get_vad(kind: str = "auto", threshold: float = 0.3):
    """'auto' -> Silero varsa Silero, yoksa enerji. 'silero' zorunlu kılar.

    Eşik 0,3: Silero'nun varsayılanı 0,5, CREMA-D/RAVDESS'teki yüksek yoğunluklu bağırma/korku
    kayıtlarının 43'ünü "konuşma yok" sayıyordu. 0,25–0,35 arası 21 sentetik negatifin (gürültü,
    sinüs, akor, vibrato...) hiçbirini kabul etmedi, 0,2 vibratoyu kabul etti; aralığın ortası seçildi.
    Seçimde duygu etiketi ya da test tahmini kullanılmadı."""
    kind = (kind or "auto").lower()
    key = f"{kind}@{threshold}"
    if key in _CACHE:
        return _CACHE[key]
    if kind in ("auto", "silero"):
        try:
            vad = SileroVAD(threshold=threshold)
        except ImportError:
            if kind == "silero":
                raise
            vad = EnergyVAD()
    elif kind == "energy":
        vad = EnergyVAD()
    else:
        raise ValueError(f"bilinmeyen VAD: {kind}")
    _CACHE[key] = vad
    return vad
