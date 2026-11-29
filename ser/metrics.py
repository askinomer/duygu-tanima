"""Metrikler her zaman y_true / y_pred'den yeniden hesaplanır; sabit etiket sözlüğü kullanılır.

UAR ve macro-F1, değerlendirilen kümede desteği (support) > 0 olan sınıflar üzerinden alınır;
eksik sınıflar `missing_classes` alanında açıkça yazılır ve rapora "N/A" olarak geçer. Böylece
örneğin korku/tiksinme içermeyen bir test kümesinde altı sınıf UAR'ı varmış gibi raporlanmaz.

Model seçim skoru `validation_macro_uar_by_corpus`: doğrulama kümesindeki her korpusun UAR'ı
(o korpusta desteği olan sınıflar üzerinden) hesaplanır ve korpuslar EŞİT ağırlıkla ortalanır.
Böylece kayıt sayısı büyük İngilizce korpuslar Almanca başarısızlığını gizleyemez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute(y_true, y_pred, classes: list[str]) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    support = cm.sum(1)
    predicted = cm.sum(0)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.full(k, np.nan), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    f1 = np.divide(2 * precision * np.nan_to_num(recall), precision + np.nan_to_num(recall),
                   out=np.zeros(k), where=(precision + np.nan_to_num(recall)) > 0)
    present = support > 0
    n = int(support.sum())
    return {
        "n": n,
        "acc": float(tp.sum() / n) if n else float("nan"),
        "uar": float(np.nanmean(recall[present])) if present.any() else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "present_classes": [c for c, p in zip(classes, present) if p],
        "missing_classes": [c for c, p in zip(classes, present) if not p],
        "per_class": {c: {"precision": float(precision[i]), "recall": None if np.isnan(recall[i]) else float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])} for i, c in enumerate(classes)},
        "confusion": cm.tolist(),
        "classes": list(classes),
    }


def breakdown(df: pd.DataFrame, classes: list[str], by: str) -> dict:
    return {str(g): compute(sub.y_true, sub.y_pred, classes) for g, sub in df.groupby(by)}


def selection_score(df: pd.DataFrame, classes: list[str]) -> tuple[float, dict]:
    per = {c: compute(s.y_true, s.y_pred, classes)["uar"] for c, s in df.groupby("corpus")}
    vals = [v for v in per.values() if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), per


def bootstrap_ci(df: pd.DataFrame, classes: list[str], group_col: str = "speaker_id", metric: str = "uar",
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Konuşmacı/oturum düzeyinde bootstrap: gruplar yeniden örneklenir (pencere/kayıt bağımsız sayılmaz)."""
    groups = df[group_col].astype(str).values
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return {"low": None, "high": None, "n_groups": int(len(uniq))}
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    yt, yp = df.y_true.values, df.y_pred.values
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        vals.append(compute(yt[ii], yp[ii], classes)[metric])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"low": float(lo), "high": float(hi), "n_groups": int(len(uniq)), "n_boot": n_boot}


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, list[dict]]:
    conf = probs.max(1)
    pred = probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out, total = [], 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            acc = float((pred[m] == y[m]).mean())
            c = float(conf[m].mean())
            total += m.mean() * abs(acc - c)
            out.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()), "acc": acc, "conf": c})
    return float(total), out


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    oh = np.zeros_like(probs)
    oh[np.arange(len(y)), y] = 1
    return float(np.mean(np.sum((probs - oh) ** 2, 1)))


def uncertainty_score(probs: np.ndarray, criterion: str) -> np.ndarray:
    """Yüksek = daha emin. max_prob | margin | neg_entropy."""
    if criterion == "max_prob":
        return probs.max(1)
    if criterion == "margin":
        s = np.sort(probs, 1)
        return s[:, -1] - s[:, -2]
    if criterion == "entropy":
        return np.sum(probs * np.log(np.clip(probs, 1e-12, 1)), 1)
    raise ValueError(criterion)
