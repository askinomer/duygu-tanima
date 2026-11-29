"""Yalnız eğitimde kullanılan veri artırma. Test/kalibrasyon örneklerine uygulanmaz.

Renkli sentetik gürültü (eski hattaki gibi), isteğe bağlı gerçek arka plan gürültüsü klasörü,
simüle oda yankısı, ses seviyesi, basit codec/bant sınırlama ve ±%10 hız. Gürültü kaynağı
klasörü verilirse dosyalar sabit tohumla train/robustness-test olarak ayrık ikiye bölünür.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

SR = 16000


def colored_noise(n: int, rng: np.random.Generator, beta: float) -> np.ndarray:
    """1/f^beta gürültü (0 beyaz, 1 pembe, 2 kahverengi)."""
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / f ** (beta / 2)
    x = np.fft.irfft(spec, n)
    return (x / (x.std() + 1e-9)).astype(np.float32)


def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(y):
        noise = np.tile(noise, int(np.ceil(len(y) / len(noise))))
    noise = noise[: len(y)]
    p_s = np.mean(y ** 2) + 1e-12
    p_n = np.mean(noise ** 2) + 1e-12
    return (y + noise * np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))).astype(np.float32)


def simulated_rir(rng: np.random.Generator, rt60: float) -> np.ndarray:
    n = int(SR * min(1.0, rt60 * 1.2))
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h[0] = 1.0
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


def reverb(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import fftconvolve
    out = fftconvolve(y, simulated_rir(rng, float(rng.uniform(0.2, 0.8))))[: len(y)]
    return (out * (np.abs(y).max() / (np.abs(out).max() + 1e-9))).astype(np.float32)


def codec_like(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    if rng.random() < 0.5:  # telefon bandı
        sos = butter(6, [300, 3400], btype="band", fs=SR, output="sos")
        return sosfilt(sos, y).astype(np.float32)
    mu = 255.0  # 8-bit mu-law niceleme
    c = np.sign(y) * np.log1p(mu * np.abs(np.clip(y, -1, 1))) / np.log1p(mu)
    c = np.round(c * 127) / 127
    return (np.sign(c) * ((1 + mu) ** np.abs(c) - 1) / mu).astype(np.float32)


def speed(y: np.ndarray, factor: float) -> np.ndarray:
    import librosa
    return librosa.resample(y, orig_sr=SR, target_sr=int(SR / factor), res_type="soxr_hq").astype(np.float32)


def split_noise_files(noise_dir: str | None) -> tuple[list[Path], list[Path]]:
    if not noise_dir:
        return [], []
    files = sorted(Path(noise_dir).rglob("*.wav"))
    train = [f for f in files if int(hashlib.sha1(f.name.encode()).hexdigest(), 16) % 5 != 0]
    test = [f for f in files if f not in set(train)]
    return train, test


class Augmenter:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.noise_train, _ = split_noise_files(cfg.get("noise_dir"))
        self._noise_cache: dict[Path, np.ndarray] = {}

    def _real_noise(self, rng):
        import soundfile as sf
        f = self.noise_train[int(rng.integers(len(self.noise_train)))]
        if f not in self._noise_cache:
            y, sr = sf.read(str(f), dtype="float32", always_2d=True)
            y = y.mean(1)
            if sr != SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            self._noise_cache[f] = y
        return self._noise_cache[f]

    def __call__(self, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
        c, ops = self.cfg, []
        if rng.random() < c.get("p_speed", 0.0):
            lo, hi = c.get("speed_range", [0.9, 1.1])
            f = float(rng.uniform(lo, hi))
            y = speed(y, f)
            ops.append(f"speed{f:.2f}")
        if rng.random() < c.get("p_reverb", 0.0):
            y = reverb(y, rng)
            ops.append("reverb")
        if rng.random() < c.get("p_noise", 0.0):
            snr = float(rng.uniform(*c.get("snr_db", [0, 20])))
            if self.noise_train and rng.random() < 0.5:
                y = add_noise(y, self._real_noise(rng), snr)
                ops.append(f"realnoise{snr:.0f}")
            else:
                beta = float(rng.choice([0.0, 1.0, 2.0]))
                y = add_noise(y, colored_noise(len(y), rng, beta), snr)
                ops.append(f"noise{beta:.0f}@{snr:.0f}")
        if rng.random() < c.get("p_codec", 0.0):
            y = codec_like(y, rng)
            ops.append("codec")
        if rng.random() < c.get("p_gain", 0.0):
            g = float(rng.uniform(-12, 6))
            y = y * 10 ** (g / 20)
            ops.append(f"gain{g:.0f}")
        peak = np.abs(y).max()
        if peak > 1.0:
            y = y / peak
        return y.astype(np.float32), ops
