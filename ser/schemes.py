"""Manifest -> eğitim/doğrulama/kalibrasyon/test alt kümeleri (bölme şemaları).

deploy : manifestin grup bazlı train/val/calib/test sütunu (yeni deploy modeli, değerlendirme B)
kfold  : eski benchmark (A). split.corpora içindeki korpus(lar)da test katı k, doğrulama katı k+1,
         kalan katlar eğitim. RAVDESS 8 sınıf için split.label_space: ravdess8.
cross  : kaynak korpusta grup bazlı model seçimi (val_fold), hedef korpusun TÜM grupları test.
"""
from __future__ import annotations

import pandas as pd

from .labels import CLASSES, IEMOCAP4_CLASSES, RAVDESS8_CLASSES

LABEL_SPACES = {"common6": CLASSES, "ravdess8": RAVDESS8_CLASSES, "iemocap4": IEMOCAP4_CLASSES}


def _audio_ok(df: pd.DataFrame) -> pd.Series:
    r = df["exclusion_reason"].fillna("")
    return (r == "") | r.str.startswith("label_not_in_main6") | r.str.startswith("unknown_label")


def select(df: pd.DataFrame, cfg) -> tuple[dict[str, pd.DataFrame], list[str], str]:
    sp = cfg["split"]
    scheme = sp.get("scheme", "deploy")
    space = sp.get("label_space", "common6")
    classes = LABEL_SPACES[space]
    df = df.copy()
    if space == "ravdess8":
        df["label"] = df["original_label"].where(_audio_ok(df))
    elif space == "iemocap4":
        df["label"] = df["canonical_label"].where(df["exclusion_reason"].fillna("") == "")
    else:
        df["label"] = df["canonical_label"].where(df["exclusion_reason"].fillna("") == "")
    df = df[df["label"].isin(classes)].copy()
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)}).astype(int)
    if sp.get("subset"):
        df = df[df["subset"].fillna("").str.startswith(sp["subset"]) | ~df["corpus"].isin(sp.get("subset_corpora", ["emodb"]))]

    if scheme == "deploy":
        if sp.get("corpora"):
            df = df[df.corpus.isin(sp["corpora"])]
        parts = {k: df[df.split == k] for k in ("train", "val", "calib", "test")}
        tag = "deploy"
    elif scheme == "kfold":
        df = df[df.corpus.isin(sp["corpora"])]
        folds = sorted(df["fold"].astype(str).unique(), key=lambda x: (len(x), x))
        k = str(sp["fold"])
        v = folds[(folds.index(k) + 1) % len(folds)]
        f = df["fold"].astype(str)
        parts = {"train": df[(f != k) & (f != v)], "val": df[f == v], "calib": df.iloc[0:0], "test": df[f == k]}
        tag = f"kfold-test{k}-val{v}"
    elif scheme == "cross":
        src = df[df.corpus.isin(sp["source"])]
        tgt = df[df.corpus.isin(sp["target"])]
        v = str(sp["val_fold"])
        f = src["fold"].astype(str)
        parts = {"train": src[f != v], "val": src[f == v], "calib": src.iloc[0:0], "test": tgt}
        tag = f"cross-{'+'.join(sp['source'])}-to-{'+'.join(sp['target'])}-val{v}"
    else:
        raise ValueError(f"bilinmeyen şema: {scheme}")
    for a in parts:
        for b in parts:
            if a < b and len(parts[a]) and len(parts[b]):
                inter = set(parts[a].speaker_id) & set(parts[b].speaker_id)
                inter = {s for s in inter if "unknown@" not in str(s)}
                if inter:
                    raise ValueError(f"{a} ve {b} konuşmacı paylaşıyor: {sorted(inter)[:5]}")
    return {k: v.reset_index(drop=True) for k, v in parts.items()}, classes, tag
