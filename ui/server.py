"""Sunum arayüzü: yerel web sunucusu.

    python ui/server.py                 # http://127.0.0.1:8765 adresini tarayıcıda açar
    python ui/server.py --no-model      # yalnız sonuç sayfaları (PyTorch gerekmez)
    python ui/server.py --backbone pretrained/wavlm-large-hf --port 8080

Sonuç sayfaları yalnız Python standart kütüphanesiyle çalışır. Canlı deneme sayfası için
requirements.txt kurulu olmalı ve orijinal WavLM-Large bir kez hazırlanmalı:
    python src/convert_wavlm.py --download     # ~1,3 GB, pretrained/wavlm-large-hf
Model arka planda yüklenir; bu sırada diğer sayfalar kullanılabilir.

Kayıt gezgininde ses çalmak için RAVDESS ve EmoDB wav dosyaları data/raw/ (ya da
prepare_data.py çıktısı data/processed/16k/) altında olmalı; yoksa gezgin sesi olmadan çalışır.
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import re
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATIC = HERE / "static"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import aggregate  # noqa: E402

MAX_UPLOAD = 40 * 1024 * 1024  # bayt
MAX_SECONDS = 30.0             # daha uzun kayıtların ilk 30 saniyesi kullanılır
FILES = {  # arayüzden bağlanan proje dosyaları
    "rapor.pdf": ROOT / "report" / "Konusmadan_Duygu_Tanima_Rapor.pdf",
}
UTT_RE = re.compile(r"^[0-9A-Za-z-]{4,32}$")


# ---------------------------------------------------------------------------
# Ses dosyaları
# ---------------------------------------------------------------------------
class AudioIndex:
    """utt_id -> wav yolu. Önce prepare_data.py çıktısı, yoksa ham veri aranır."""

    def __init__(self):
        self.paths = {"ravdess": {}, "emodb": {}}
        for corpus in self.paths:
            for base in (ROOT / "data" / "raw" / corpus, ROOT / "data" / "processed" / "16k" / corpus):
                if base.exists():
                    for p in base.rglob("*.wav"):
                        if not p.name.startswith("."):
                            self.paths[corpus][p.stem] = p  # processed (16 kHz, kırpılmış) sonra gelir, öncelikli

    def counts(self):
        return {c: len(v) for c, v in self.paths.items()}

    def get(self, corpus, utt):
        return self.paths.get(corpus, {}).get(utt)


# ---------------------------------------------------------------------------
# Canlı model
# ---------------------------------------------------------------------------
class LiveModel:
    def __init__(self, backbone: str | None, head: str | None, enabled: bool):
        self.backbone = backbone
        self.head = head
        self.state = "disabled" if not enabled else "waiting"
        self.message = "Sunucu --no-model ile başlatıldı." if not enabled else ""
        self.rec = None
        self.lock = threading.Lock()
        self.loaded_in = None
        if enabled:
            threading.Thread(target=self._load, daemon=True).start()

    def _resolve_backbone(self):
        if self.backbone:
            return self.backbone
        local = ROOT / "pretrained" / "wavlm-large-hf"
        return str(local) if (local / "config.json").exists() else None

    def _load(self):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            import librosa  # noqa: F401
            import soundfile  # noqa: F401
        except ImportError as e:
            self.state = "unavailable"
            self.message = (f"Canlı deneme için gereken paket bulunamadı ({e.name}). "
                            "Proje klasöründe: pip install -r requirements.txt")
            return
        name = self._resolve_backbone()
        if name is None:
            self.state = "setup"
            self.message = ("Demo modeli, Microsoft'un orijinal WavLM-Large ağırlıklarıyla eğitildi; bu ağırlıklar "
                            "bilgisayarda yok. Bir kez şunu çalıştırıp sunucuyu yeniden başlatın: "
                            "python src/convert_wavlm.py --download  (yaklaşık 1,3 GB indirir)")
            return
        self.backbone = name
        self.state = "loading"
        self.message = f"WavLM-Large yükleniyor ({Path(name).name if Path(name).exists() else name})."
        t0 = time.time()
        try:
            from emotion_recognizer import DEFAULT_HEAD, EmotionRecognizer
            self.rec = EmotionRecognizer(name, self.head or DEFAULT_HEAD)
            # ilk çağrı yavaş olur; ısındır
            import numpy as np
            self.rec.analyze(np.zeros(16000, dtype=np.float32), 16000)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.state = "error"
            self.message = f"Model yüklenemedi: {e}"
            return
        self.loaded_in = round(time.time() - t0, 1)
        self.state = "ready"
        self.message = f"WavLM-Large ve demo modeli hazır ({self.loaded_in} sn'de yüklendi)."
        print(f"[model] {self.message}", flush=True)

    def status(self):
        out = {"state": self.state, "message": self.message, "backbone": self.backbone}
        if self.rec is not None:
            out["classes"] = self.rec.classes
            out["layer_weights"] = [round(w, 5) for w in self.rec.layer_weights]
        return out

    def predict(self, wav_bytes: bytes) -> dict:
        import numpy as np
        import soundfile as sf
        y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        clipped = len(y) > MAX_SECONDS * sr
        if clipped:
            y = y[: int(MAX_SECONDS * sr)]
        if len(y) < sr * 0.3:
            raise ValueError("Kayıt çok kısa (en az 0,3 saniye olmalı).")
        if float(np.abs(y).max()) < 1e-4:
            raise ValueError("Kayıtta ses yok gibi görünüyor (sinyal neredeyse sıfır).")
        t0 = time.time()
        with self.lock:
            r = self.rec.analyze(y, sr)
        r["elapsed"] = round(time.time() - t0, 3)
        r["clipped"] = clipped
        r["sr_in"] = sr
        return r


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class App:
    def __init__(self, args):
        t0 = time.time()
        data, utts = aggregate.build_all()
        self.audio = AudioIndex()
        for corpus, block in utts.items():
            have = self.audio.paths[corpus]
            for row in block["rows"]:
                row["audio"] = row["id"] in have
        self.data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        self.utts_json = json.dumps(utts, ensure_ascii=False, separators=(",", ":")).encode()
        print(f"[veri] sonuçlar toplandı ({time.time() - t0:.2f} sn); ses dosyaları: {self.audio.counts()}",
              flush=True)
        self.model = LiveModel(args.backbone, args.head, enabled=not args.no_model)

    def status(self):
        return {"model": self.model.status(), "audio": self.audio.counts(),
                "files": {k: v.exists() for k, v in FILES.items()}}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DuyguTanima/1.0"

        def log_message(self, fmt, *args):  # yalnız hataları yaz
            if len(args) > 1 and str(getattr(args[1], "value", args[1])).startswith(("4", "5")):
                sys.stderr.write("[http] %s\n" % (fmt % args))

        # -- yanıt yardımcıları -------------------------------------------------
        def _send(self, code, body: bytes, ctype: str, cache=False, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _error(self, code, msg):
            self._json({"error": msg}, code)

        def _file(self, path: Path, ctype=None, cache=False):
            try:
                body = path.read_bytes()
            except OSError:
                return self._error(404, "Dosya bulunamadı.")
            ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
                ctype += "; charset=utf-8"
            self._send(200, body, ctype, cache=cache)

        # -- GET ----------------------------------------------------------------
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/api/data":
                return self._send(200, app.data_json, "application/json; charset=utf-8")
            if path == "/api/utterances":
                return self._send(200, app.utts_json, "application/json; charset=utf-8")
            if path == "/api/status":
                return self._json(app.status())
            if path.startswith("/api/audio/"):
                parts = path[len("/api/audio/"):].split("/")
                if len(parts) != 2 or not UTT_RE.match(parts[1]):
                    return self._error(400, "Geçersiz kayıt adı.")
                p = app.audio.get(parts[0], parts[1])
                if p is None:
                    return self._error(404, "Bu kaydın ses dosyası bu bilgisayarda yok.")
                return self._file(p, "audio/wav", cache=True)
            if path.startswith("/files/"):
                p = FILES.get(path[len("/files/"):])
                if p is None or not p.exists():
                    return self._error(404, "Dosya bulunamadı.")
                return self._file(p)
            # statik dosyalar; bilinmeyen yollar tek sayfalık uygulamaya döner
            rel = path.lstrip("/") or "index.html"
            target = (STATIC / rel).resolve()
            if STATIC.resolve() in target.parents and target.is_file():
                return self._file(target)
            return self._file(STATIC / "index.html")

        # -- POST ---------------------------------------------------------------
        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/predict":
                return self._error(404, "Bilinmeyen adres.")
            if app.model.state != "ready":
                return self._error(503, app.model.message or "Model hazır değil.")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._error(413, "Ses dosyası boş ya da çok büyük.")
            body = self.rfile.read(n)
            try:
                return self._json(app.model.predict(body))
            except ValueError as e:
                return self._error(422, str(e))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._error(500, f"Tahmin sırasında hata: {e}")

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Konuşmadan Duygu Tanıma, sunum arayüzü")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backbone", default=None,
                    help="dönüştürülmüş WavLM klasörü (varsayılan: pretrained/wavlm-large-hf). "
                         "Not: Hugging Face'teki microsoft/wavlm-large farklı ağırlıklar içerir, "
                         "demo modeli onunla doğru çalışmaz.")
    ap.add_argument("--head", default=None, help="demo modeli (varsayılan: models/demo_wavlm_wls_common6.pt)")
    ap.add_argument("--no-model", action="store_true", help="canlı modeli yükleme")
    ap.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    args = ap.parse_args()

    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"[sunucu] {url}  (durdurmak için Ctrl+C)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[sunucu] kapatıldı")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
