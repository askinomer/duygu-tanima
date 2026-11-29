"""Sunum arayüzü için deney sonuçlarını toplar.

Yalnız Python standart kütüphanesini kullanır; böylece sonuç sayfaları PyTorch kurulu olmayan
bir bilgisayarda da açılır. Hesaplar src/analyze_results.py ile aynıdır (kat ortalaması ± örneklem
std, birleşik karışıklık matrisi, kesin Wilcoxon işaretli sıra testi); çıktı results/summary.md,
results/paired.md ve results/breakdown.md ile birebir tutar.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
SPLITS = ROOT / "splits"
MODELS = ROOT / "models"

# src/common.py ile aynı sıra (orada numpy içe aktarıldığı için burada tekrarlanıyor)
RAVDESS_CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
COMMON6 = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
TR_NAMES = {
    "neutral": "nötr", "calm": "sakin", "happy": "mutlu", "sad": "üzgün",
    "angry": "öfkeli", "fearful": "korkmuş", "disgust": "tiksinmiş",
    "surprised": "şaşkın", "boredom": "sıkılmış",
}
RAVDESS_FOLDS = [[4 * k + i for i in range(1, 5)] for k in range(6)]
EMODB_FOLDS = [["03", "08"], ["10", "09"], ["11", "13"], ["12", "14"], ["15", "16"]]

RAVDESS_TEXT = {"s01": "Kids are talking by the door.", "s02": "Dogs are sitting by the door."}
EMODB_TEXT = {
    "a01": "Der Lappen liegt auf dem Eisschrank.",
    "a02": "Das will sie am Mittwoch abgeben.",
    "a04": "Heute abend könnte ich es ihm sagen.",
    "a05": "Das schwarze Stück Papier befindet sich da oben neben dem Holzstück.",
    "a07": "In sieben Stunden wird es soweit sein.",
    "b01": "Was sind denn das für Tüten, die da unter dem Tisch stehen?",
    "b02": "Sie haben es gerade hochgetragen und jetzt gehen sie wieder runter.",
    "b03": "An den Wochenenden bin ich jetzt immer nach Hause gefahren und habe Agnes besucht.",
    "b09": "Ich will das eben wegbringen und dann mit Karl was trinken gehen.",
    "b10": "Die wird auf dem Platz sein, wo wir sie immer hinlegen.",
}

MODEL_INFO = {
    "baseline_bilstm": {"label": "Baseline", "long": "log-Mel + CNN-BiLSTM"},
    "baseline_bilstm_aug": {"label": "Baseline + artırma", "long": "log-Mel + CNN-BiLSTM, veri artırmalı"},
    "wavlm_large_frozen_wls": {"label": "WavLM dondurulmuş",
                               "long": "WavLM-Large, dondurulmuş + ağırlıklı katman toplamı"},
    "wavlm_large_frozen_wls_aug": {"label": "WavLM dondurulmuş + artırma",
                                   "long": "WavLM-Large, dondurulmuş + ağırlıklı katman toplamı, veri artırmalı"},
    "wavlm_large_ft2": {"label": "WavLM kısmi fine-tune", "long": "WavLM-Large, üst 2 katman eğitildi"},
}

# results/paired.md ile aynı karşılaştırmalar
PAIRS = [
    ("ravdess8_spk", "ravdess", "wavlm_large_frozen_wls", "baseline_bilstm"),
    ("ravdess8_spk", "ravdess", "wavlm_large_ft2", "baseline_bilstm"),
    ("ravdess8_spk", "ravdess", "wavlm_large_ft2", "wavlm_large_frozen_wls"),
    ("ravdess8_spk", "ravdess", "wavlm_large_frozen_wls_aug", "wavlm_large_frozen_wls"),
    ("ravdess8_spk", "ravdess", "baseline_bilstm_aug", "baseline_bilstm"),
    ("ravdess8_spk", "ravdess", "wavlm_large_frozen_wls_aug", "baseline_bilstm_aug"),
    ("ravdess8_spk", "ravdess_snr10", "wavlm_large_frozen_wls_aug", "wavlm_large_frozen_wls"),
    ("ravdess8_spk", "ravdess_snr10", "baseline_bilstm_aug", "baseline_bilstm"),
    ("ravdess8_spk", "ravdess_snr0", "wavlm_large_frozen_wls_aug", "wavlm_large_frozen_wls"),
    ("ravdess8_spk", "ravdess_snr0", "baseline_bilstm_aug", "baseline_bilstm"),
]


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _r(x, n=6):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, n)


def uar(y, p, classes=None):
    """Ağırlıksız ortalama duyarlılık: y'de bulunan sınıfların duyarlılık ortalaması
    (sklearn balanced_accuracy_score ile aynı)."""
    present = sorted(set(y)) if classes is None else classes
    rec = []
    for c in present:
        idx = [i for i, t in enumerate(y) if t == c]
        if idx:
            rec.append(sum(p[i] == c for i in idx) / len(idx))
    return sum(rec) / len(rec) if rec else float("nan")


def wilcoxon_exact(d):
    """İki yönlü kesin Wilcoxon işaretli sıra testi (scipy.stats.wilcoxon, küçük n)."""
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    stat = min(w_plus, sum(ranks) - w_plus)
    hits = sum(1 for mask in range(1 << n)
               if sum(ranks[k] for k in range(n) if mask >> k & 1) <= stat + 1e-9)
    return min(1.0, 2 * hits / (1 << n))


def load_runs():
    runs = {}
    for f in sorted(RESULTS.glob("*/*/fold*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        runs.setdefault((f.parent.parent.name, f.parent.name), []).append(r)
    for v in runs.values():
        v.sort(key=lambda r: r["fold"])
    return runs


def load_meta():
    with open(DATA / "metadata.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_splits():
    with open(SPLITS / "splits.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Bölümler
# ---------------------------------------------------------------------------
def build_summary(runs):
    rows = []
    for (exp, model), rs in sorted(runs.items()):
        if "tests" not in rs[0]:
            continue
        for test in rs[0]["tests"]:
            raw = [(r["fold"], r["tests"][test]["metrics"]) for r in rs if test in r["tests"]]
            row = {"exp": exp, "model": model, "test": test, "n": len(raw),
                   "folds": [{"fold": k, **{m: _r(v) for m, v in mt.items()}} for k, mt in raw],
                   "_raw": {k: mt["uar"] for k, mt in raw}}
            for m in ("acc", "uar", "f1"):
                xs = [mt[m] for _, mt in raw]
                row[m], row[m + "_sd"] = _r(statistics.mean(xs)), _r(_sd(xs))
            rows.append(row)
    return rows


def build_paired(summary):
    idx = {(r["exp"], r["model"], r["test"]): r["_raw"] for r in summary}
    out = []
    for exp, test, a, b in PAIRS:
        qa, qb = idx.get((exp, a, test)), idx.get((exp, b, test))
        if not qa or not qb:
            continue
        common = sorted(set(qa) & set(qb))
        d = [100 * (qa[k] - qb[k]) for k in common]
        out.append({"exp": exp, "test": test, "a": a, "b": b, "n": len(d),
                    "diff": _r(statistics.mean(d), 4), "wins": sum(x > 0 for x in d),
                    "per_fold": [_r(x, 2) for x in d], "p": _r(wilcoxon_exact(d), 4)})
    return out


def build_confusion(runs):
    out = {}
    for (exp, model), rs in runs.items():
        if "tests" not in rs[0]:
            continue
        n = len(rs[0]["classes"])
        for test in rs[0]["tests"]:
            cm = [[0] * n for _ in range(n)]
            for r in rs:
                t = r["tests"].get(test)
                if not t:
                    continue
                for y, p in zip(t["y"], t["pred"]):
                    cm[y][p] += 1
            out[f"{exp}|{model}|{test}"] = {"classes": rs[0]["classes"], "counts": cm}
    return out


def build_breakdown(runs, meta):
    by_id = {m["utt_id"]: m for m in meta if m["corpus"] == "ravdess"}
    rows = []
    for model in ("baseline_bilstm", "baseline_bilstm_aug", "wavlm_large_frozen_wls",
                  "wavlm_large_frozen_wls_aug", "wavlm_large_ft2"):
        rs = runs.get(("ravdess8_spk", model))
        if not rs:
            continue
        utt, y, p = [], [], []
        for r in rs:
            t = r["tests"]["ravdess"]
            utt += t["utt_id"]
            y += t["y"]
            p += t["pred"]
        sub = [by_id[u] for u in utt]
        groups = {
            "tümü": [True] * len(y),
            "kadın": [s["gender"] == "f" for s in sub],
            "erkek": [s["gender"] == "m" for s in sub],
            "normal şiddet": [s["intensity"] == "normal" for s in sub],
            "güçlü şiddet": [s["intensity"] == "strong" for s in sub],
        }
        for g, mask in groups.items():
            yy = [a for a, m in zip(y, mask) if m]
            pp = [a for a, m in zip(p, mask) if m]
            rows.append({"model": model, "group": g, "n": len(yy), "uar": _r(uar(yy, pp))})
    return rows


def build_probe(runs):
    rs = runs.get(("ravdess8_spk", "wavlm_large_probe"))
    if not rs:
        return None
    per = [[l["uar"] for l in r["layers"]] for r in rs]
    L = len(per[0])
    cols = [[f[i] for f in per] for i in range(L)]
    return {"folds": [[_r(x) for x in f] for f in per],
            "mean": [_r(statistics.mean(c)) for c in cols],
            "sd": [_r(_sd(c)) for c in cols]}


def build_layer_weights(runs):
    out = {}
    for (exp, model), rs in runs.items():
        if "layer_weights" not in rs[0]:
            continue
        ws = [r["layer_weights"] for r in rs]
        out[f"{exp}|{model}"] = {"folds": [[_r(x, 5) for x in w] for w in ws],
                                 "mean": [_r(statistics.mean(c), 5) for c in zip(*ws)]}
    return out


def build_training(runs):
    out = {}
    for (exp, model), rs in runs.items():
        if "history" not in rs[0]:
            continue
        folds = []
        for r in rs:
            h = r["history"]
            val = [x["val_uar"] for x in h]
            folds.append({"fold": r["fold"], "epochs_run": r["epochs_run"],
                          "best_epoch": val.index(max(val)) + 1, "best_val_uar": _r(r["best_val_uar"]),
                          "train_seconds": r.get("train_seconds"),
                          "loss": [_r(x["train_loss"]) for x in h], "val_uar": [_r(x) for x in val]})
        out[f"{exp}|{model}"] = {
            "folds": folds,
            "mean_seconds": _r(statistics.mean(f["train_seconds"] or 0 for f in folds), 1),
            "mean_epochs": _r(statistics.mean(f["epochs_run"] for f in folds), 1),
            "config": rs[0].get("config"),
        }
    return out


def build_dataset(meta, splits):
    corpora = {}
    for c in ("ravdess", "emodb"):
        rows = [m for m in meta if m["corpus"] == c]
        spk = {}
        for m in rows:
            spk.setdefault(m["speaker"], m["gender"])
        emo = {}
        for m in rows:
            emo[m["emotion"]] = emo.get(m["emotion"], 0) + 1
        dur = [float(m["dur"]) for m in rows]
        raw = [float(m["dur_raw"]) for m in rows]
        corpora[c] = {
            "n": len(rows), "speakers": len(spk),
            "female": sum(g == "f" for g in spk.values()), "male": sum(g == "m" for g in spk.values()),
            "emotions": emo, "orig_sr": sorted({int(m["orig_sr"]) for m in rows}),
            "dur": {"mean": _r(statistics.mean(dur), 2), "median": _r(statistics.median(dur), 2),
                    "min": _r(min(dur), 2), "max": _r(max(dur), 2)},
            "dur_raw": {"mean": _r(statistics.mean(raw), 2), "median": _r(statistics.median(raw), 2)},
            "hist": [sum(1 for d in dur if i * 0.25 <= d < (i + 1) * 0.25) for i in range(36)],
        }
    # konuşmacı x kat matrisi (konuşmacıdan bağımsız ve rastgele bölme)
    rav = [s for s in splits if s["corpus"] == "ravdess"]
    actors = sorted({s["speaker"] for s in rav})
    spk_m = {a: [0] * 6 for a in actors}
    rnd_m = {a: [0] * 6 for a in actors}
    for s in rav:
        spk_m[s["speaker"]][int(s["spk_fold"])] += 1
        rnd_m[s["speaker"]][int(s["rnd_fold"])] += 1
    gender = {m["speaker"]: m["gender"] for m in meta}
    return {
        "corpora": corpora, "hist_step": 0.25,
        "ravdess_folds": [[f"R{a:02d}" for a in f] for f in RAVDESS_FOLDS],
        "emodb_folds": [[f"E{s}" for s in f] for f in EMODB_FOLDS],
        "gender": gender,
        "actor_fold": {"actors": actors, "spk": [spk_m[a] for a in actors], "rnd": [rnd_m[a] for a in actors]},
        "emodb_fold_sizes": [sum(1 for s in splits if s["corpus"] == "emodb" and int(s["spk_fold"]) == k)
                             for k in range(5)],
        "ravdess_text": RAVDESS_TEXT, "emodb_text": EMODB_TEXT,
    }


def build_utterances(runs, meta):
    """Kayıt gezgini: her kaydın kendi test katındaki (out-of-fold) tahmin olasılıkları."""
    rav_models = [m for m in MODEL_INFO if ("ravdess8_spk", m) in runs]
    probs = {}
    folds = {}
    for m in rav_models:
        for r in runs[("ravdess8_spk", m)]:
            t = r["tests"]["ravdess"]
            for u, pr in zip(t["utt_id"], t["prob"]):
                probs.setdefault(u, {})[m] = [round(x, 3) for x in pr]
                folds[u] = r["fold"]
    rav_rows = []
    for m in meta:
        if m["corpus"] != "ravdess":
            continue
        u = m["utt_id"]
        rav_rows.append({"id": u, "spk": m["speaker"], "g": m["gender"],
                         "y": RAVDESS_CLASSES.index(m["emotion"]), "int": m["intensity"],
                         "text": m["text"], "rep": int(m["rep"]), "dur": float(m["dur"]),
                         "fold": folds.get(u), "p": probs.get(u, {})})

    emo_models = [m for m in ("baseline_bilstm", "wavlm_large_frozen_wls")]
    eprobs, efolds = {}, {}
    for src in ("R", "E", "RE"):
        for m in emo_models:
            for r in runs.get((f"cross6_{src}", m), []):
                t = r["tests"]["emodb"]
                for u, pr in zip(t["utt_id"], t["prob"]):
                    eprobs.setdefault(u, {})[f"{m}|{src}"] = [round(x, 3) for x in pr]
                    efolds[u] = r["fold"]
    emo_rows = []
    for m in meta:
        if m["corpus"] != "emodb" or not m["emotion6"]:
            continue
        u = m["utt_id"]
        emo_rows.append({"id": u, "spk": m["speaker"], "g": m["gender"],
                         "y": COMMON6.index(m["emotion6"]), "text": m["text"], "dur": float(m["dur"]),
                         "fold": efolds.get(u), "p": eprobs.get(u, {})})
    return {
        "ravdess": {"classes": RAVDESS_CLASSES, "models": rav_models, "rows": rav_rows},
        "emodb": {"classes": COMMON6, "models": emo_models, "sources": ["R", "E", "RE"], "rows": emo_rows},
    }


def build_all():
    runs = load_runs()
    meta = load_meta()
    splits = load_splits()
    summary = build_summary(runs)
    paired = build_paired(summary)
    for r in summary:
        del r["_raw"]
    demo = MODELS / "demo_wavlm_wls_common6.json"
    data = {
        "classes": {"ravdess": RAVDESS_CLASSES, "common6": COMMON6},
        "tr": TR_NAMES,
        "models": MODEL_INFO,
        "summary": summary,
        "paired": paired,
        "confusion": build_confusion(runs),
        "breakdown": build_breakdown(runs, meta),
        "probe": build_probe(runs),
        "layer_weights": build_layer_weights(runs),
        "training": build_training(runs),
        "dataset": build_dataset(meta, splits),
        "demo_model": json.loads(demo.read_text(encoding="utf-8")) if demo.exists() else None,
    }
    return data, build_utterances(runs, meta)


if __name__ == "__main__":
    # Kontrol: results/*.md ile karşılaştırmak için kısa döküm
    d, u = build_all()
    for r in d["summary"]:
        print(f"{r['exp']:13s} {r['model']:27s} {r['test']:14s} UAR {100 * r['uar']:5.1f} ± {100 * r['uar_sd']:4.1f}")
    for p in d["paired"]:
        print(f"{p['test']:14s} {p['a']:27s} - {p['b']:27s} {p['diff']:+6.1f} {p['wins']}/{p['n']} p={p['p']:.3f}")
    for b in d["breakdown"]:
        print(f"{b['model']:27s} {b['group']:14s} {b['n']:5d} {100 * b['uar']:.1f}")
    print("probe en iyi katman:", max(range(25), key=lambda i: d["probe"]["mean"][i]))
    print("kayıt:", len(u["ravdess"]["rows"]), len(u["emodb"]["rows"]),
          "boyut:", len(json.dumps(d)) // 1024, "KB +", len(json.dumps(u)) // 1024, "KB")
