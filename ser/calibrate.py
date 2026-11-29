"""Sıcaklık ölçekleme (temperature scaling) ve cevap vermeme eşiği — YALNIZ kalibrasyon bölmesinde.

    python -m ser.calibrate --run runs/v2/<profil>/<ad>/seed42

Tek bir sıcaklık sınıf sıralamasını değiştirmez; doğruluğu artırmaz, yalnız olasılıkların
güvenilirliğini düzeltir. Belirsizlik eşiği, config'te önceden ilan edilen ölçüte göre seçilir:
`calibration.abstain_criterion` (max_prob | margin | entropy) ve `calibration.target_coverage`
(kalibrasyon kümesinde kabul edilecek oran). Eşik test kümesinde ARANMAZ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .evalcore import frame, split_logits
from .metrics import brier, compute, ece, nll, softmax, uncertainty_score


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    import torch
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def reliability_plot(bins_before, bins_after, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=130)
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for b, lab, col in ((bins_before, "ham", "#c0504d"), (bins_after, "kalibre", "#2a78d6")):
        ax.plot([x["conf"] for x in b], [x["acc"] for x in b], marker="o", ms=3, color=col, label=lab)
    ax.set_xlabel("ortalama güven")
    ax.set_ylabel("doğruluk")
    ax.legend(frameon=False)
    ax.set_title("Güvenilirlik (kalibrasyon kümesi)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibrate(run_dir: Path, device: str | None = None) -> dict:
    cfg, art, sub, logits, classes = split_logits(run_dir, "calib", device)
    c = cfg["calibration"]
    y = sub.y.to_numpy()
    if len(y) < 200:
        print(f"[uyarı] kalibrasyon kümesi küçük ({len(y)} kayıt); sıcaklık ve eşik kararsız olabilir.")
    T = fit_temperature(logits, y)
    p0, p1 = softmax(logits), softmax(logits, T)
    e0, b0 = ece(p0, y, c["ece_bins"])
    e1, b1 = ece(p1, y, c["ece_bins"])
    crit = c["abstain_criterion"]
    score = uncertainty_score(p1, crit)
    thr = float(np.quantile(score, 1 - float(c["target_coverage"])))
    acc_mask = score >= thr
    by_corpus = {}
    for corp in sorted(sub.corpus.unique()):
        m = (sub.corpus == corp).to_numpy()
        by_corpus[corp] = {"n": int(m.sum()), "ece_before": ece(p0[m], y[m], c["ece_bins"])[0],
                           "ece_after": ece(p1[m], y[m], c["ece_bins"])[0], "nll_after": nll(p1[m], y[m]),
                           "coverage": float(acc_mask[m].mean())}
    res = {"method": "temperature", "temperature": T, "fitted_on": "calib", "n_calib": int(len(y)),
           "nll_before": nll(p0, y), "nll_after": nll(p1, y), "brier_before": brier(p0, y), "brier_after": brier(p1, y),
           "ece_before": e0, "ece_after": e1, "reliability_before": b0, "reliability_after": b1,
           "abstain": {"criterion": crit, "target_coverage": float(c["target_coverage"]), "threshold": thr,
                       "calib_coverage": float(acc_mask.mean()),
                       "calib_accepted_metrics": compute(y[acc_mask], p1[acc_mask].argmax(1), classes)
                       if acc_mask.any() else None},
           "by_corpus": by_corpus, "classes": classes, "model_epoch": art["epoch"]}
    run_dir = Path(run_dir)
    (run_dir / "calibration.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    frame(sub, logits, classes, p1).to_csv(run_dir / "calib_predictions.csv", index=False)
    reliability_plot(b0, b1, run_dir / "reliability_calib.png")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.calibrate")
    ap.add_argument("--run", required=True, help="koşu klasörü (otomatik 'en son' seçimi yapılmaz)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    r = calibrate(Path(a.run), a.device)
    print(f"T={r['temperature']:.3f}  NLL {r['nll_before']:.4f}->{r['nll_after']:.4f}  "
          f"ECE {r['ece_before']:.4f}->{r['ece_after']:.4f}  eşik({r['abstain']['criterion']})="
          f"{r['abstain']['threshold']:.3f}, kalibrasyon kapsaması {r['abstain']['calib_coverage']:.3f}")


if __name__ == "__main__":
    main()
