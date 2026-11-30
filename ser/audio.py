"""Eğitim, değerlendirme, CLI ve arayüzün ORTAK kullandığı ses işlemcisi.

Sıra (spec §10):
  1. çöz (kanal seçimi veri adaptörünce belirlenir; varsayılan mono ortalama)
  2. sonluluk, süre, kırpılma (clipping) kontrolü; 16 kHz'e yeniden örnekleme (soxr_hq)
  3. seviye, konuşma miktarı ve kalite işaretleri
  4. VAD ile konuşma aralıkları; baş/son kenar payıyla kırpılır, iç duraklamalar silinmez
  5. tek örnek normalizasyonu (sıfır ortalama, birim varyans) modele girerken
  6. uzun ses gizlice kesilmez: 8 sn'lik pencereler (4 sn kaydırma) hâlinde değerlendirilir

Eski hat (src/prepare_data.py) farklı kırpma kullanır; bu yüzden ön işleme sürümü "v2"dir ve
eski sonuçların bu işlemciyle aynı kalacağı iddia edilmez.
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .vad import get_vad

SR = 16000
VERSION = "v2"

# kullanıcıya gösterilen durumlar (UI ve API aynı kodları kullanır)
STATUS_TEXT = {
    "ok": "Analiz edildi.",
    "invalid": "Ses dosyası çözülemedi ya da bozuk.",
    "too_short": "Kayıt çok kısa.",
    "too_long": "Kayıt izin verilen süreden uzun.",
    "silent": "Kayıtta ses yok (sinyal neredeyse sıfır).",
    "no_speech": "Konuşma algılanamadı.",
    "too_little_speech": "Yeterli konuşma algılanamadı.",
}


class AudioError(ValueError):
    def __init__(self, status: str, message: str | None = None):
        super().__init__(message or STATUS_TEXT.get(status, status))
        self.status = status


@dataclass
class AudioReport:
    status: str = "ok"
    message: str = ""
    sample_rate_in: int = 0
    channels_in: int = 0
    duration_s: float = 0.0
    peak: float = 0.0
    rms_dbfs: float = -120.0
    clipping_ratio: float = 0.0
    speech_segments: list = field(default_factory=list)
    speech_seconds: float = 0.0
    trim_s: tuple = (0.0, 0.0)
    used_seconds: float = 0.0
    windows: list = field(default_factory=list)
    flags: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trim_s"] = list(self.trim_s)
        return d


def normalize(y: np.ndarray) -> np.ndarray:
    """WavLM-Large girişi: sıfır ortalama, birim varyans (eski hatla aynı)."""
    y = y.astype(np.float32, copy=False)
    return (y - y.mean()) / (y.std() + 1e-7)


def resample(y: np.ndarray, sr: int, target: int = SR) -> np.ndarray:
    if sr == target:
        return y.astype(np.float32, copy=False)
    import librosa
    return librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=target, res_type="soxr_hq").astype(np.float32)


def pcm16_sha256(y16k: np.ndarray) -> str:
    """Kanonik PCM özeti: 16 kHz mono int16. Codec/kapsayıcı farkı olan kopyaları yakalar."""
    q = np.clip(np.round(y16k * 32767.0), -32768, 32767).astype("<i2")
    return hashlib.sha256(q.tobytes()).hexdigest()


def decode(source, channel: int | None = None, max_bytes: int | None = None, max_seconds: float | None = None):
    """Dosya yolu veya bayt -> (float32 mono, sr, kanal sayısı). Çözülemeyen ses AudioError('invalid').

    max_seconds verilirse süre, örnekler belleğe açılmadan önce başlıktan denetlenir (sıkıştırılmış
    büyük dosyaların bellekte patlamasını önler)."""
    try:
        if isinstance(source, (bytes, bytearray)):
            if max_bytes and len(source) > max_bytes:
                raise AudioError("too_long", "Dosya boyutu sınırı aşıldı.")
            f = io.BytesIO(source)
        else:
            f = str(source)
        if max_seconds:
            try:
                info = sf.info(f)
                if info.frames > 0 and info.frames / info.samplerate > max_seconds:
                    raise AudioError("too_long", f"Kayıt {info.frames / info.samplerate:.0f} sn; en fazla "
                                                 f"{max_seconds:.0f} sn kabul ediliyor.")
            except AudioError:
                raise
            except Exception:  # noqa: BLE001  başlık okunamadı; aşağıda çözümleme denenecek
                pass
            if isinstance(f, io.BytesIO):
                f.seek(0)
        try:
            y, sr = sf.read(f, dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001  soundfile'ın çözemediği kapsayıcılar (mp3/m4a...)
            import librosa
            if isinstance(f, io.BytesIO):
                f.seek(0)
            y, sr = librosa.load(f, sr=None, mono=False)
            y = np.atleast_2d(y).T.astype(np.float32)
    except AudioError:
        raise
    except Exception as e:  # noqa: BLE001
        raise AudioError("invalid", f"Ses dosyası çözülemedi: {type(e).__name__}") from e
    n_ch = y.shape[1]
    if channel is None:
        mono = y.mean(axis=1)
    else:
        if channel >= n_ch:
            raise AudioError("invalid", f"{channel}. kanal yok (dosyada {n_ch} kanal var).")
        mono = y[:, channel]
    return np.ascontiguousarray(mono, dtype=np.float32), int(sr), n_ch


class AudioProcessor:
    def __init__(self, sample_rate: int = SR, vad: str = "auto", vad_margin_seconds: float = 0.25,
                 min_speech_seconds: float = 1.0, max_input_seconds: float | None = 120.0,
                 max_window_seconds: float = 8.0, window_hop_seconds: float = 4.0,
                 min_input_seconds: float = 0.3, vad_threshold: float = 0.3, **_ignored):
        assert sample_rate == SR, "WavLM 16 kHz bekler"
        self.sr = sample_rate
        self.vad = get_vad(vad, vad_threshold)
        self.margin = vad_margin_seconds
        self.min_speech = min_speech_seconds
        self.max_input = max_input_seconds
        self.win = max_window_seconds
        self.hop = window_hop_seconds
        self.min_input = min_input_seconds

    @classmethod
    def from_config(cls, cfg, **over):
        a = dict(cfg["audio"])
        a.update(over)
        return cls(**a)

    def signature(self) -> dict:
        return {"version": VERSION, "sr": self.sr, "resampler": "librosa-soxr_hq", "mono": "mean|adapter-channel",
                "vad": self.vad.signature(), "vad_margin_s": self.margin, "window_s": self.win,
                "hop_s": self.hop, "normalize": "zero-mean-unit-var"}

    def signature_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.signature(), sort_keys=True).encode()).hexdigest()[:12]

    # -- ana giriş ------------------------------------------------------------------
    def process(self, source, sr: int | None = None, channel: int | None = None, *,
                enforce_max: bool = True, min_speech: float | None = None,
                max_bytes: int | None = None) -> tuple[np.ndarray, AudioReport]:
        """Kaynak (yol/bayt veya sr ile numpy dizi) -> (kırpılmış 16 kHz mono, rapor).

        Rapor durumu "ok" değilse dönen dizi boş olabilir; çağıran tarafından sınıflandırma YAPILMAZ.
        """
        rep = AudioReport()
        try:
            if isinstance(source, np.ndarray):
                if sr is None:
                    raise AudioError("invalid", "numpy girişi için örnekleme hızı gerekli")
                y = source.astype(np.float32)
                n_ch = 1 if y.ndim == 1 else y.shape[1]
                if y.ndim > 1:
                    y = y.mean(axis=1) if channel is None else y[:, channel]
            else:
                y, sr, n_ch = decode(source, channel, max_bytes=max_bytes,
                                     max_seconds=self.max_input if enforce_max else None)
        except AudioError as e:
            rep.status, rep.message = e.status, str(e)
            return np.zeros(0, np.float32), rep
        rep.sample_rate_in, rep.channels_in = int(sr), int(n_ch)
        rep.duration_s = round(len(y) / sr, 4) if sr else 0.0
        if not np.all(np.isfinite(y)):
            return self._fail(rep, "invalid", "Ses sonlu olmayan değerler (NaN/inf) içeriyor.")
        if rep.duration_s < self.min_input:
            return self._fail(rep, "too_short", f"Kayıt çok kısa ({rep.duration_s:.2f} sn).")
        if enforce_max and self.max_input and rep.duration_s > self.max_input:
            return self._fail(rep, "too_long",
                              f"Kayıt {rep.duration_s:.0f} sn; en fazla {self.max_input:.0f} sn kabul ediliyor.")
        if np.abs(y).max() > 1.0 + 1e-6:  # int ölçekli dizi
            y = y / 32768.0
        y16 = resample(y, sr, self.sr)
        rep.peak = float(np.abs(y16).max()) if y16.size else 0.0
        rep.rms_dbfs = round(float(20 * np.log10(np.sqrt(np.mean(y16 ** 2)) + 1e-12)), 2)
        rep.clipping_ratio = round(float(np.mean(np.abs(y) >= 0.999)), 5)
        if rep.clipping_ratio > 0.01:
            rep.flags.append("clipping")
        if rep.peak < 1e-4:
            return self._fail(rep, "silent")
        segs = self.vad.segments(y16, self.sr)
        rep.speech_segments = [[round(s, 3), round(e, 3)] for s, e in segs]
        rep.speech_seconds = round(sum(e - s for s, e in segs), 3)
        need = self.min_speech if min_speech is None else min_speech
        if not segs:
            return self._fail(rep, "no_speech")
        if rep.speech_seconds < need:
            return self._fail(rep, "too_little_speech",
                              f"Yalnız {rep.speech_seconds:.1f} sn konuşma algılandı; en az {need:.1f} sn gerekli.")
        a = max(0, int((segs[0][0] - self.margin) * self.sr))
        b = min(len(y16), int((segs[-1][1] + self.margin) * self.sr))
        out = y16[a:b]
        rep.trim_s = (round(a / self.sr, 3), round(b / self.sr, 3))
        rep.used_seconds = round(len(out) / self.sr, 3)
        rep.windows = [[round(s / self.sr, 3), round(e / self.sr, 3)] for s, e in self.window_bounds(len(out))]
        if len(rep.windows) > 1:
            rep.flags.append("multi_window")
        rep.message = STATUS_TEXT["ok"]
        return out, rep

    @staticmethod
    def _fail(rep: AudioReport, status: str, message: str | None = None):
        rep.status, rep.message = status, message or STATUS_TEXT[status]
        return np.zeros(0, np.float32), rep

    def window_bounds(self, n: int) -> list[tuple[int, int]]:
        """n örneklik sinyali en fazla `win` sn'lik pencerelere böler; son pencere sona hizalanır."""
        w, h = int(self.win * self.sr), int(self.hop * self.sr)
        if n <= w:
            return [(0, n)]
        starts = list(range(0, n - w + 1, h))
        if starts[-1] + w < n:
            starts.append(n - w)
        return [(s, s + w) for s in starts]

    def windows(self, y: np.ndarray) -> list[np.ndarray]:
        return [y[a:b] for a, b in self.window_bounds(len(y))]


def write_pcm16(path: Path, y: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(str(tmp), y, sr, subtype="PCM_16", format="WAV")
    tmp.replace(path)


def read_pcm(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if sr != SR:
        raise ValueError(f"{path}: beklenen 16 kHz, bulunan {sr}")
    return y
