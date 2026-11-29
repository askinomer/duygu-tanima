"""python -m ser.data {status,download,prepare,audit} --config configs/v2/<profil>.yaml"""
from __future__ import annotations

import argparse
import sys

from ..config import load_config, parse_overrides, project_root
from .adapters import REGISTRY, AccessRequired, get_adapter
from .manifest import manifest_path
from .sources import effective_status, load_sources


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.data")
    ap.add_argument("command", choices=["status", "download", "prepare", "audit"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sources", default=None, help="data_sources.yaml (varsayılan: repo kökü)")
    ap.add_argument("--only", nargs="*", help="yalnız bu kaynaklar")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="var olan manifesti yedekleyip yeniden üret")
    ap.add_argument("--set", nargs="*", default=[], help="config üzerine yaz: anahtar.alt=değer")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    sources = load_sources(a.sources)

    if a.command == "status":
        for r in effective_status(cfg, sources):
            flag = "*" if r["enabled_in_profile"] else " "
            print(f"{flag} {r['source']:<14} {r['effective']:<16} {'(zorunlu) ' if r['required'] else ''}{r['detail']}")
        print("\n* = bu profilde etkin")
        return 0

    if a.command == "download":
        failed = []
        for key, d in cfg["datasets"].items():
            if not (d or {}).get("enabled") or (a.only and key not in a.only):
                continue
            entry = dict(sources.get(key, {}))
            entry.update(d or {})
            if key not in REGISTRY:
                print(f"[{key}] importer yok; durum: {entry.get('access_status')}")
                continue
            ad = get_adapter(key, entry, cfg.path("data_root"))
            try:
                print(f"[{key}] indiriliyor/denetleniyor")
                ad.download()
            except AccessRequired as e:
                print(f"[{key}] awaiting_access: {e}")
                failed.append(key)
            except Exception as e:  # noqa: BLE001  bir kaynak diğerlerini durdurmasın
                print(f"[{key}] HATA: {e}")
                failed.append(key)
        if failed:
            print("Erişim/indirme tamamlanmayan kaynaklar:", ", ".join(failed))
        return 0

    if a.command == "prepare":
        from .prepare import prepare
        prepare(cfg, sources_path=a.sources, workers=a.workers, overwrite=a.overwrite)
        return 0

    if a.command == "audit":
        from .audit import audit
        out = cfg.path("reports_root") / cfg["profile"]
        legacy = project_root() / "data" / "raw" / "emodb"
        rep = audit(manifest_path(cfg), out, legacy if legacy.exists() else None)
        print((out / "audit.md").read_text())
        return 0 if rep["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
