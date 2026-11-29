"""Seçilmiş ve dondurulmuş bir koşunun değerlendirmesi.

    python -m ser.evaluate --run runs/v2/<profil>/<ad>/seed42 --split test
    python -m ser.evaluate --run ... --negatives synthetic        # konuşma olmayan girdilerde yanlış kabul
    python -m ser.evaluate --run ... --latency 200                # p50/p95 gecikme, tepe RAM

Raporlar: genel (havuzlanmış), korpus, dil ve sınıf bazında; konuşmacı/oturum düzeyinde bootstrap
güven aralıkları; kalibrasyon varsa kapsama + kabul edilenlerde doğruluk/UAR + reddedilen sayısı.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evalcore import frame, split_logits
from .metrics import bootstrap_ci, breakdown, compute, ece, nll, softmax, uncertainty_score
from .runtime import load_calibration


def evaluate(run_dir: Path, split: str, device=None, n_boot: int = 1000) -> dict:
    run_dir = Path(run_dir)
    cfg, art, sub, logits, classes = split_logits(run_dir, split, device)
    cal = load_calibration(run_dir)
    if split == "calib" and cal:
        print("[uyarı] kalibrasyon kendi bölmesinde değerlendiriliyor; bu sonuç iyimserdir.")
    T = cal["temperature"] if cal else 1.0
    probs = softmax(logits, T)
    ev = frame(sub, logits, classes, probs)
    out = {"run": str(run_dir), "split": split, "model_epoch": art["epoch"], "seed": art["seed"],
           "calibrated": cal is not None, "overall_pooled": compute(ev.y_true, ev.y_pred, classes),
           "by_corpus": breakdown(ev, classes, "corpus"), "by_language": breakdown(ev, classes, "language")}
    grp = "group_id"
    out["bootstrap_uar_by_corpus"] = {c: bootstrap_ci(s, classes, grp, "uar", n_boot) for c, s in ev.groupby("corpus")}
    out["bootstrap_uar_by_language"] = {c: bootstrap_ci(s, classes, grp, "uar", n_boot) for c, s in ev.groupby("language")}
    out["macro_uar_by_corpus"] = float(np.nanmean([v["uar"] for v in out["by_corpus"].values()]))
    y = ev.y_true.to_numpy()
    out["nll"] = nll(probs, y)
    out["ece"] = ece(probs, y)[0]
    if cal:
        ab = cal["abstain"]
        s = uncertainty_score(probs, ab["criterion"])
        acc = s >= ab["threshold"]
        ev["accepted"] = acc
        out["selective"] = {
            "criterion": ab["criterion"], "threshold": ab["threshold"], "coverage": float(acc.mean()),
            "n_total": int(len(acc)), "n_rejected": int((~acc).sum()),
            "n_errors_all": int((ev.y_true != ev.y_pred).sum()),
            "n_errors_accepted": int(((ev.y_true != ev.y_pred) & acc).sum()),
            "accepted": compute(y[acc], ev.y_pred.to_numpy()[acc], classes) if acc.any() else None,
            "by_corpus": {c: {"coverage": float(g.accepted.mean()),
                              "accepted_uar": compute(g.y_true[g.accepted], g.y_pred[g.accepted], classes)["uar"]
                              if g.accepted.any() else None} for c, g in ev.groupby("corpus")}}
    od = run_dir / "eval" / split
    od.mkdir(parents=True, exist_ok=True)
    ev.to_csv(od / "predictions.csv", index=False)
    (od / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (od / "report.md").write_text(report_md(out, classes))
    failures = ev[ev.y_true != ev.y_pred].copy()
    pcols = [f"p_{c}" for c in classes]
    failures["conf"] = failures[pcols].max(axis=1)
    failures.sort_values("conf", ascending=False).head(50).to_csv(od / "failures_top50.csv", index=False)
    return out


def _f(x):
    return "N/A" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def report_md(out: dict, classes) -> str:
    L = [f"# Değerlendirme: {out['split']}", "", f"Koşu `{out['run']}`, epoch {out['model_epoch']}, tohum {out['seed']}, "
         f"kalibrasyon: {'var' if out['calibrated'] else 'yok'}.", "",
         "| Kapsam | n | Acc | UAR | Macro-F1 | UAR %95 GA | Eksik sınıflar |", "|---|---:|---:|---:|---:|---|---|"]
    for name, block, boot in (("dil", out["by_language"], out["bootstrap_uar_by_language"]),
                              ("korpus", out["by_corpus"], out["bootstrap_uar_by_corpus"])):
        for k, m in block.items():
            b = boot.get(k, {})
            ci = f"{_f(b.get('low'))}–{_f(b.get('high'))}" if b.get("low") is not None else "N/A"
            L.append(f"| {name}: {k} | {m['n']} | {_f(m['acc'])} | {_f(m['uar'])} | {_f(m['macro_f1'])} | {ci} | "
                     f"{', '.join(m['missing_classes']) or '-'} |")
    m = out["overall_pooled"]
    L.append(f"| tümü (havuz) | {m['n']} | {_f(m['acc'])} | {_f(m['uar'])} | {_f(m['macro_f1'])} | - | - |")
    L += ["", f"Korpus UAR'larının eşit ağırlıklı ortalaması: {_f(out['macro_uar_by_corpus'])}", "",
          "## Sınıf bazında (havuz)", "", "| Sınıf | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for c, v in m["per_class"].items():
        L.append(f"| {c} | {_f(v['precision'])} | {_f(v['recall'])} | {_f(v['f1'])} | {v['support']} |")
    L += ["", "## Karışıklık matrisi (havuz, satır = gerçek)", "", "| | " + " | ".join(classes) + " |",
          "|---|" + "---:|" * len(classes)]
    for c, row in zip(classes, m["confusion"]):
        L.append(f"| {c} | " + " | ".join(map(str, row)) + " |")
    if out.get("selective"):
        s = out["selective"]
        a = s["accepted"] or {}
        L += ["", "## Cevap vermeme (kalibrasyon kümesinde seçilen eşik)", "",
              f"- Ölçüt {s['criterion']}, eşik {s['threshold']:.3f}; kapsama {_f(s['coverage'])}%",
              f"- Toplam {s['n_total']}, reddedilen (Belirsiz) {s['n_rejected']}; tüm hatalar {s['n_errors_all']}, "
              f"kabul edilenlerde hata {s['n_errors_accepted']}",
              f"- Kabul edilenlerde Acc {_f(a.get('acc'))}, UAR {_f(a.get('uar'))} (bu sayı genel başarı DEĞİLDİR)"]
    L += ["", f"NLL {out['nll']:.4f}, ECE {out['ece']:.4f}", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------
def synthetic_negatives(seed: int = 0) -> list[tuple[str, np.ndarray]]:
    from .augment import colored_noise
    rng = np.random.default_rng(seed)
    sr, n = 16000, 16000 * 4
    t = np.arange(n) / sr
    out = [("sessizlik", np.zeros(n, np.float32)),
           ("çok kısa", (0.1 * rng.standard_normal(2400)).astype(np.float32))]
    for beta, name in ((0, "beyaz"), (1, "pembe"), (2, "kahverengi")):
        for lvl in (0.01, 0.1):
            out.append((f"{name} gürültü {lvl}", (lvl * colored_noise(n, rng, beta)).astype(np.float32)))
    for f0 in (220.0, 440.0):
        out.append((f"sinüs {f0:.0f} Hz", (0.3 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)))
    chord = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0)) / 3
    env = (np.sin(2 * np.pi * 2 * t) > 0).astype(np.float32)
    out.append(("akor (müzik benzeri)", (0.3 * chord * env).astype(np.float32)))
    out.append(("kırpılmış kare dalga", np.clip(np.sign(np.sin(2 * np.pi * 150 * t)) * 1.5, -1, 1).astype(np.float32)))
    out.append(("tık sesleri", np.where(rng.random(n) < 0.001, 0.9, 0.0).astype(np.float32)))
    return out


def negatives(predictor, items, out_path: Path | None = None) -> dict:
    res = []
    for name, y in items:
        r = predictor.analyze(y, sr=16000)
        res.append({"input": name, "status": r["status"], "label": r.get("label")})
    accepted = sum(1 for r in res if r["status"] == "ok")
    out = {"n": len(res), "false_accept": accepted, "false_accept_rate": accepted / max(len(res), 1), "items": res}
    if out_path:
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def latency(predictor, paths: list[Path]) -> dict:
    times = []
    for p in paths:
        t0 = time.perf_counter()
        predictor.analyze(Path(p))
        times.append(time.perf_counter() - t0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / (2**30 if sys.platform == "darwin" else 2**20)
    return {"n": len(times), "p50_s": float(np.percentile(times, 50)), "p95_s": float(np.percentile(times, 95)),
            "mean_s": float(np.mean(times)), "peak_rss_gb": round(rss_gb, 3), "device": str(predictor.device)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.evaluate")
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default=None, choices=["val", "calib", "test"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--negatives", default=None, help="'synthetic' ya da wav klasörü")
    ap.add_argument("--latency", type=int, default=0, help="N test kaydında gecikme ölçümü")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args(argv)
    run = Path(a.run)
    if a.split:
        out = evaluate(run, a.split, a.device, a.bootstrap)
        print((run / "eval" / a.split / "report.md").read_text())
    if a.negatives or a.latency:
        from .inference import Predictor
        pred = Predictor(run)
        if a.negatives:
            items = synthetic_negatives() if a.negatives == "synthetic" else \
                [(p.name, p) for p in sorted(Path(a.negatives).rglob("*.wav"))]
            if a.negatives != "synthetic":
                items = [(n, __import__("soundfile").read(str(p), dtype="float32")[0]) for n, p in items]
            r = negatives(pred, items, run / "eval" / "negatives.json")
            print(f"Negatif küme: {r['n']} girdi, yanlış kabul {r['false_accept']} ({100 * r['false_accept_rate']:.1f}%)")
            for it in r["items"]:
                print(f"  {it['input']:<28} {it['status']:<18} {it['label'] or ''}")
        if a.latency:
            _, _, sub, _, _ = split_logits(run, "test", a.device)
            r = latency(pred, [Path(p) for p in sub.audio_path.head(a.latency)])
            (run / "eval" / "latency.json").write_text(json.dumps(r, indent=2))
            print(r)


if __name__ == "__main__":
    main()
