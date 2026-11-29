"""Koşuları özetler: config başına tohum/kat ortalaması ± std (doğrulama seçim skoru ve varsa test).

    python -m ser.report --runs runs/v2 --out reports/v2/summary.md

Test sütunları yalnız `ser.evaluate --split test` çalıştırılmış koşular için dolar. Tek tohumlu ya da
duman testi koşuları ayrıca işaretlenir; en iyi görünen tek tohum seçilmez, hepsi raporlanır.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect(root: Path) -> list[dict]:
    out = []
    for st in sorted(root.rglob("status.json")):
        rd = st.parent
        if ".old-" in rd.name:  # --overwrite yedekleri sayılmaz
            continue
        s = json.loads(st.read_text())
        rel = rd.relative_to(root).parts
        rec = {"run": str(rd), "profile": rel[0], "name": rel[1], "tag": "/".join(rel[2:-1]) or "deploy",
               "seed": rel[-1], "state": s.get("state"), "val_selection": s.get("val_selection")}
        tm = rd / "eval" / "test" / "metrics.json"
        if tm.exists():
            m = json.loads(tm.read_text())
            rec["test_by_corpus_uar"] = {k: v["uar"] for k, v in m["by_corpus"].items()}
            rec["test_by_language_uar"] = {k: v["uar"] for k, v in m["by_language"].items()}
            rec["test_macro_uar_by_corpus"] = m["macro_uar_by_corpus"]
            if m.get("selective"):
                rec["coverage"] = m["selective"]["coverage"]
        out.append(rec)
    return out


def _ms(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    if not v:
        return "–"
    return f"{100 * np.mean(v):.1f} ± {100 * np.std(v):.1f} (n={len(v)})" if len(v) > 1 else f"{100 * v[0]:.1f} (n=1)"


def to_md(recs: list[dict]) -> str:
    groups = defaultdict(list)
    for r in recs:
        groups[(r["profile"], r["name"])].append(r)
    L = ["# v2 koşu özeti", "", "Ortalama ± std, tohum ve (varsa) katlar üzerinden. `n=1` satırları tek koşudur; "
         "duman testi (`smoke`) profili nihai sonuç değildir.", "",
         "| Profil | Config | Bitmiş/Toplam | Doğrulama seçim skoru | Test: korpus UAR ort. | Test: en | Test: de |",
         "|---|---|---:|---|---|---|---|"]
    for (prof, name), rs in sorted(groups.items()):
        fin = [r for r in rs if r["state"] == "finished"]
        L.append(f"| {prof} | {name} | {len(fin)}/{len(rs)} | {_ms([r['val_selection'] for r in fin])} | "
                 f"{_ms([r.get('test_macro_uar_by_corpus') for r in fin])} | "
                 f"{_ms([r.get('test_by_language_uar', {}).get('en') for r in fin])} | "
                 f"{_ms([r.get('test_by_language_uar', {}).get('de') for r in fin])} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.report")
    ap.add_argument("--runs", default="runs/v2")
    ap.add_argument("--out", default="reports/v2/summary.md")
    a = ap.parse_args(argv)
    recs = collect(Path(a.runs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_md(recs))
    out.with_suffix(".json").write_text(json.dumps(recs, indent=2, ensure_ascii=False))
    print(out.read_text())


if __name__ == "__main__":
    main()
