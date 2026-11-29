"""Tekilleştirme grupları, konuşmacı/oturum grupları ve deploy bölmesi.

Kural: önce bölme, sonra veri artırma/pencereleme. Aynı konuşmacı, aynı ikili oturum (iki oyuncu
birlikte) ve aynı kanonik PCM özetine sahip kopyalar tek grupta tutulur; gruplar bölmeler arasında
paylaşılmaz.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

DYADIC = {"iemocap", "msp_improv"}  # grup = oturum (iki oyuncu birlikte)

# Küçük korpuslar için açık, belgelenmiş deploy bölmesi (konuşmacı listeleri).
DEPLOY_FIXED = {
    "ravdess": {
        "test": [f"ravdess:{a:02d}" for a in (1, 2, 3, 4)],
        "calib": [f"ravdess:{a:02d}" for a in (5, 6)],
        "val": [f"ravdess:{a:02d}" for a in (7, 8, 9, 10)],
    },
    "emodb": {  # 10 konuşmacı: test 2 (E+K), val 2 (E+K), calib 1, train 5
        "test": ["emodb:03", "emodb:08"],
        "val": ["emodb:10", "emodb:09"],
        "calib": ["emodb:11"],
    },
}
AUTO_QUOTA = {"test": 0.15, "val": 0.10, "calib": 0.10}


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    h = df["canonical_pcm_sha256"].fillna("")
    counts = h[h != ""].value_counts()
    dups = set(counts[counts > 1].index)
    df["duplicate_group_id"] = [f"dup:{x[:12]}" if x in dups else "" for x in h]
    return df


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """group_id: konuşmacı (ikili oturumlu korpuslarda oturum); kopyalar union-find ile birleşir."""
    df = df.copy()
    base = np.where(df["corpus"].isin(DYADIC) & df["session_id"].notna(), df["session_id"], df["speaker_id"])
    uf = _UF()
    for g in base:
        uf.find(g)
    for _, sub in df[df["duplicate_group_id"].fillna("") != ""].groupby("duplicate_group_id"):
        gs = list(dict.fromkeys(base[sub.index]))
        for g in gs[1:]:
            uf.union(gs[0], g)
    df["group_id"] = [uf.find(g) for g in base]
    return df


def _stable(x: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{x}".encode()).hexdigest()


def _auto_split(groups: pd.DataFrame, seed: int, quota: dict) -> dict:
    """Gruplar cinsiyet tabakalı, tohumla sabit sırada; kotaya göre test/val/calib, kalan train."""
    out = {}
    for _, g in groups.groupby(groups["gender"].fillna("u")):
        order = sorted(g.index, key=lambda x: _stable(x, seed))
        n = len(order)
        take = {k: int(round(v * n)) for k, v in quota.items()}
        i = 0
        for k in ("test", "val", "calib"):
            for gid in order[i:i + take[k]]:
                out[gid] = k
            i += take[k]
        for gid in order[i:]:
            out[gid] = "train"
    return out


def assign_deploy_splits(df: pd.DataFrame, cfg: dict | None = None, seed: int = 2026) -> pd.DataFrame:
    """Bölme grup düzeyinde atanır; bir grup (konuşmacı/oturum + kopya birleşimi) tek bölmeye düşer.

    Sıra: (1) küçük korpusların sabit konuşmacı listeleri ve MSP resmi bölümleri grupları zorlar;
    çelişen zorlamalar açık hata verir. (2) Kalan gruplar korpus bazında, cinsiyet tabakalı, tohumla
    sabit kotalarla atanır. Böylece korpuslar arası kopyalar da aynı bölmede kalır.
    """
    df = df.copy()
    fixed = dict(DEPLOY_FIXED)
    fixed.update(((cfg or {}).get("split", {}) or {}).get("deploy_fixed", {}) or {})
    active = (df["exclusion_reason"].fillna("") == "").to_numpy()
    bench = df["_benchmark_only"].fillna(False).astype(bool).to_numpy() if "_benchmark_only" in df else np.zeros(len(df), bool)
    pool = df[active & ~bench]
    forced: dict[str, str] = {}

    def force(gid, split, why):
        prev = forced.get(gid)
        if prev and prev != split:
            raise ValueError(f"{gid} grubu iki farklı bölmeye zorlanıyor ({prev} / {split}; {why}). "
                             "Kopya ya da ortak konuşmacı sabit listelerle çelişiyor.")
        forced[gid] = split

    for corpus, spec in fixed.items():
        m = {spk: k for k, members in spec.items() for spk in members}
        sub = pool[pool.corpus == corpus]
        for gid, spk in zip(sub.group_id, sub.speaker_id):
            force(gid, m.get(spk, "train"), f"sabit liste {corpus}")
    msp = pool[pool.corpus == "msp_podcast"]
    row_split = pd.Series(index=df.index, dtype=object)
    if len(msp):
        ms = _msp_splits(msp, seed)
        row_split[ms.index] = ms
        # MSP resmi bölümleri satır düzeyinde korunur (bozulmaz); resmi bölümler arası konuşmacı
        # çakışması varsa leakage_report bunu "protokol istisnası" olarak ayrıca raporlar.
    rest = pool[~pool.group_id.isin(forced) & (pool.corpus != "msp_podcast")]
    for corpus, sub in rest.groupby("corpus"):
        groups = sub.groupby("group_id").agg(gender=("gender", "first"))
        for gid, sp in _auto_split(groups, seed, AUTO_QUOTA).items():
            force(gid, sp, "otomatik")
    split = pd.Series("excluded", index=df.index, dtype=object)
    idx = pool.index
    split[idx] = pool.group_id.map(forced).values
    if len(msp):
        split[msp.index] = row_split[msp.index]
    split[split.isna()] = "excluded"
    split[active & bench] = "benchmark"
    df["split"] = split
    return df


def _msp_splits(sub: pd.DataFrame, seed: int) -> pd.Series:
    out = pd.Series(index=sub.index, dtype=object)
    ps = sub["provider_split"].str.lower()
    out[ps == "train"] = "train"
    out[ps.isin(["test1", "test2"])] = "test"
    dev = sub[ps == "development"]
    # Development'ı grup bazlı val (%60) / calib (%40) olarak böl; resmi sınırlar korunur
    gids = sorted(dev["group_id"].unique(), key=lambda x: _stable(x, seed))
    n_val = int(round(0.6 * len(gids)))
    gmap = {g: ("val" if i < n_val else "calib") for i, g in enumerate(gids)}
    out[dev.index] = dev["group_id"].map(gmap).values
    out[out.isna()] = "excluded"
    return out


def leakage_report(df: pd.DataFrame, keys=("speaker_id", "group_id", "duplicate_group_id", "source_recording_id")) -> dict:
    """Bölmeler arası kesişimler. Boş olmalı (MSP bilinmeyen konuşmacı istisnası raporlanır)."""
    use = df[df["split"].isin(["train", "val", "calib", "test"])]
    rep = {}
    for key in keys:
        vals = use[[key, "split", "corpus"]].dropna()
        vals = vals[vals[key].astype(str) != ""]
        if key == "source_recording_id":
            vals = vals.assign(**{key: vals["corpus"] + "|" + vals[key].astype(str)})
        multi = vals.groupby(key)["split"].nunique()
        bad = multi[multi > 1]
        if key == "speaker_id":
            bad = bad[~bad.index.str.contains("unknown@")]
        # MSP-Podcast resmi bölümleri korunur; yalnız MSP içindeki çakışma protokol istisnasıdır
        corp = vals.groupby(key)["corpus"].agg(lambda c: set(c))
        provider = [k for k in bad.index if corp[k] == {"msp_podcast"} and key in ("speaker_id", "group_id")]
        bad = bad.drop(provider)
        rep[key] = {"n_overlapping": int(len(bad)), "examples": bad.index[:10].tolist(),
                    "provider_protocol_exceptions": len(provider)}
    return rep
