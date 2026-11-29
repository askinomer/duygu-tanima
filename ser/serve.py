"""Yerel arayüzü belirli bir v2 koşusuyla başlatır (yalnız 127.0.0.1).

    python -m ser.serve --run runs/v2/<profil>/<ad>/seed42 --port 8765

Koşu klasörü açıkça verilmelidir; "en son klasör" otomatik seçilmez.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.serve")
    ap.add_argument("--run", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.run)
    if not (run / "checkpoints" / "best.pt").exists():
        sys.exit(f"{run}/checkpoints/best.pt yok; koşu bitmemiş ya da yol yanlış.")
    sys.path.insert(0, str(ROOT / "ui"))
    import server
    sys.argv = ["server.py", "--run", str(run), "--host", a.host, "--port", str(a.port)] + \
        (["--no-browser"] if a.no_browser else [])
    server.main()


if __name__ == "__main__":
    main()
