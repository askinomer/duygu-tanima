"""Yerel sunucu: tahmin akışı, paralel istek sınırı, durumlar, yalnız loopback."""
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))


class FakePredictor:
    """Gerçek AudioProcessor ile kalite kapıları; model yerine sabit skor. İlk çağrıda isteğe bağlı hata."""

    def __init__(self, delay=0.0, fail_first=False):
        from ser.audio import AudioProcessor
        self.ap = AudioProcessor(vad="energy", min_speech_seconds=0.5)
        self.classes = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
        self.info = {"kind": "v2", "calibrated": False}
        self.layer_weights = [0.04] * 25
        self.delay, self.fail_first, self.calls = delay, fail_first, 0

    def analyze(self, source, sr=None, max_bytes=None):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail_first and self.calls == 1:
            raise RuntimeError("geçici hata")
        y, rep = self.ap.process(source, sr=sr, max_bytes=max_bytes)
        if rep.status != "ok":
            return {"status": rep.status, "message": rep.message, "probs": None, "classes": self.classes}
        s = [0.1, 0.5, 0.1, 0.1, 0.1, 0.1]
        return {"status": "ok", "label": "happy", "top_label": "happy", "top": 1, "scores": s, "probs": s,
                "classes": self.classes, "score_kind": "model_score", "windows": [{"start": 0, "end": 1}],
                "mixed_windows": False, "elapsed": 0.01, "duration": rep.duration_s, "used": rep.used_seconds,
                "trim": list(rep.trim_s), "message": "ok"}


def start(pred):
    import server
    from http.server import ThreadingHTTPServer
    a = SimpleNamespace(backbone=None, head=None, no_model=True, run=None)
    app = server.App(a)
    app.model.pred = pred
    app.model.state = "ready"
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def post(url, body):
    req = urllib.request.Request(url + "/api/predict", data=body, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wav(y, sr=16000):
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV")
    return b.getvalue()


@pytest.fixture
def speech():
    from tests.conftest import speechlike
    return wav(speechlike(1, 160))


def test_predict_and_status(speech):
    srv, url = start(FakePredictor())
    try:
        code, j = post(url, speech)
        assert code == 200 and j["status"] == "ok" and j["label"] == "happy"
        code, j = post(url, wav(np.zeros(32000, np.float32)))
        assert code == 200 and j["status"] == "silent" and j["probs"] is None
        st = json.loads(urllib.request.urlopen(url + "/api/status").read())
        assert st["model"]["limits"]["max_seconds"] == 120.0
        assert urllib.request.urlopen(url + "/").read().decode().count("Sesten duygu tahmini") >= 1
        assert b"Konu\xc5\x9fmadan" in urllib.request.urlopen(url + "/presentation").read()
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url + "/../../etc/passwd")
        assert e.value.code == 404
    finally:
        srv.shutdown()


def test_parallel_requests_limited(speech):
    srv, url = start(FakePredictor(delay=0.8))
    try:
        res = []
        ts = [threading.Thread(target=lambda: res.append(post(url, speech))) for _ in range(2)]
        for t in ts:
            t.start()
            time.sleep(0.1)
        for t in ts:
            t.join()
        codes = sorted(c for c, _ in res)
        assert codes == [200, 429]
    finally:
        srv.shutdown()


def test_error_then_retry(speech):
    srv, url = start(FakePredictor(fail_first=True))
    try:
        code, j = post(url, speech)
        assert code == 500 and "hata" in j["error"]
        code, j = post(url, speech)
        assert code == 200 and j["status"] == "ok"
    finally:
        srv.shutdown()


def test_empty_or_huge_upload_rejected():
    import server
    srv, url = start(FakePredictor())
    try:
        code, _ = post(url, b"")
        assert code == 413
    finally:
        srv.shutdown()
    assert server.MAX_UPLOAD <= 25 * 1024 * 1024


def test_non_loopback_host_refused(monkeypatch):
    import server
    monkeypatch.setattr(sys, "argv", ["server.py", "--host", "0.0.0.0", "--no-model", "--no-browser"])
    with pytest.raises(SystemExit):
        server.main()
