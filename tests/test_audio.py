import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ser.audio import AudioProcessor, decode, pcm16_sha256
from tests.conftest import speechlike

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "raw" / "ravdess" / "Actor_01" / "03-01-04-01-01-01-01.wav"


def wav_bytes(y, sr=16000, ch=None):
    b = io.BytesIO()
    sf.write(b, y if ch is None else ch, sr, format="WAV")
    return b.getvalue()


@pytest.fixture(scope="module")
def ap():
    return AudioProcessor(vad="energy", min_speech_seconds=0.5)


def test_train_and_inference_preprocessing_identical(tmp_path, ap):
    """Aynı dalga: eğitim hattı (prepare -> PCM16 dosya) ile çıkarım hattı aynı kırpma ve pencereleri üretir."""
    from ser.audio import read_pcm, write_pcm16
    y = speechlike(1, 180, dur=2.0)
    src = tmp_path / "x.wav"
    sf.write(src, y, 44100 // 1 if False else 16000)
    y_inf, rep_inf = ap.process(wav_bytes(y))                  # GUI/CLI yolu (bayt)
    y_tr, rep_tr = ap.process(src, enforce_max=False, min_speech=0.3)  # prepare yolu (dosya)
    assert rep_inf.trim_s == rep_tr.trim_s and rep_inf.windows == rep_tr.windows
    write_pcm16(tmp_path / "p.wav", y_tr)
    stored = read_pcm(tmp_path / "p.wav")
    assert np.abs(stored - y_inf).max() < 1.0 / 32767 + 1e-6  # yalnız PCM16 niceleme farkı


def test_resampling_same_function(ap):
    y = speechlike(2, 150, dur=1.5)
    import librosa
    y48 = librosa.resample(y, orig_sr=16000, target_sr=48000)
    a, ra = ap.process(wav_bytes(y48, 48000))
    assert ra.status == "ok" and ra.sample_rate_in == 48000 and abs(len(a) / 16000 - ra.used_seconds) < 1e-3


def test_stereo_channel_selection_does_not_mix(ap):
    left = speechlike(3, 150)
    right = np.zeros_like(left)
    st = np.stack([left, right], 1)
    yl, _, n = decode(wav_bytes(None, ch=st), channel=0)
    yr, _, _ = decode(wav_bytes(None, ch=st), channel=1)
    ym, _, _ = decode(wav_bytes(None, ch=st), channel=None)
    assert n == 2 and np.allclose(yl, left, atol=1e-4) and np.abs(yr).max() == 0
    assert np.allclose(ym, left / 2, atol=1e-4)
    _, rep = ap.process(wav_bytes(None, ch=st), channel=1)
    assert rep.status == "silent"


@pytest.mark.parametrize("make,status", [
    (lambda: np.zeros(32000, np.float32), "silent"),
    (lambda: 0.2 * np.ones(2000, np.float32), "too_short"),
])
def test_quality_gates(ap, make, status):
    _, rep = ap.process(wav_bytes(make()))
    assert rep.status == status


def test_corrupt_and_too_long(ap):
    _, rep = ap.process(b"RIFF....garbage")
    assert rep.status == "invalid"
    long = np.zeros(16000 * 130, np.float32)
    long[::1000] = 0.1
    _, rep = ap.process(wav_bytes(long))
    assert rep.status == "too_long"
    _, rep = ap.process(wav_bytes(long), enforce_max=False)
    assert rep.status != "too_long"


def test_nonfinite_rejected(ap):
    y = speechlike(4, 150)
    y[100] = np.nan
    _, rep = ap.process(y, sr=16000)
    assert rep.status == "invalid"


def test_clipping_flagged(ap):
    y = np.clip(speechlike(5, 150) * 20, -1, 1)
    _, rep = ap.process(wav_bytes(y))
    assert "clipping" in rep.flags


def test_long_audio_windowed_not_truncated(ap):
    y = np.concatenate([speechlike(i, 150 + 10 * i, dur=2.0) for i in range(10)])  # ~28 sn
    out, rep = ap.process(wav_bytes(y))
    assert rep.status == "ok" and len(rep.windows) > 3
    assert rep.windows[-1][1] == pytest.approx(rep.used_seconds, abs=1e-3)  # son pencere sona hizalı
    assert rep.used_seconds > 20  # ilk 30 sn'ye ya da tek pencereye kesilmedi


def test_pcm_hash_detects_container_copies(tmp_path, ap):
    y = speechlike(6, 160)
    sf.write(tmp_path / "a.wav", y, 16000, subtype="PCM_16")
    sf.write(tmp_path / "b.flac", sf.read(tmp_path / "a.wav", dtype="float32")[0], 16000, subtype="PCM_16")
    a, _ = ap.process(tmp_path / "a.wav")
    b, _ = ap.process(tmp_path / "b.flac")
    assert pcm16_sha256(a) == pcm16_sha256(b)


silero = pytest.importorskip("silero_vad", reason="silero-vad yok")


def test_silero_rejects_noise_and_music_like():
    ap = AudioProcessor(vad="silero")
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 3) / 16000
    for y in (0.1 * rng.standard_normal(48000).astype(np.float32),
              (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)):
        _, rep = ap.process(y, sr=16000)
        assert rep.status in ("no_speech", "too_little_speech")


@pytest.mark.skipif(not REAL.exists(), reason="RAVDESS yok")
def test_silero_keeps_real_speech_including_sad():
    ap = AudioProcessor(vad="silero")
    _, rep = ap.process(REAL)  # 04 = sad, normal yoğunluk
    assert rep.status == "ok" and rep.speech_seconds > 1.0
