"""Manifest denetimi: sayımlar, dışlamalar, sınıf kapsamı, sızıntı ve kopya kontrolleri."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..labels import CLASSES
from .manifest import read_manifest
from .splits import leakage_report

SPLIT_ORDER = ["train", "val", "calib", "test", "benchmark", "excluded"]


def legacy_emodb_check(df: pd.DataFrame, legacy_dir: Path | None) -> dict:
    """Eski 535 EmoDB dosyalarının 2.0 'gold535' alt kümesiyle dosya adı + PCM düzeyinde eşleşmesi."""
    em = df[df.corpus == "emodb"]
    gold = set(em.loc[em.subset == "gold535", "source_recording_id"])
    out = {"n_gold535_in_v2": len(gold)}
    if legacy_dir is None or not legacy_dir.exists():
        out["legacy_dir"] = "yok (kontrol atlandı)"
        return out
    legacy = {p.stem: p for p in legacy_dir.rglob("*.wav")}
    out["n_legacy_files"] = len(legacy)
    out["only_in_legacy"] = sorted(set(legacy) - gold)[:20]
    out["only_in_v2_gold"] = sorted(gold - set(legacy))[:20]
    # kaynak dosya baytları aynı mı (aynı kayıt, farklı yayın)?
    from .manifest import file_sha256
    same = diff = 0
    sha_v2 = dict(zip(em.source_recording_id, em.source_sha256))
    for stem in sorted(gold & set(legacy)):
        if sha_v2.get(stem) == file_sha256(legacy[stem]):
            same += 1
        else:
            diff += 1
    out.update(byte_identical=same, byte_different=diff)
    return out


def audit(manifest: Path, out_dir: Path, legacy_emodb: Path | None = None) -> dict:
    df, meta = read_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep: dict = {"manifest": str(manifest), "manifest_sha256": meta.get("manifest_sha256"),
                 "profile": meta.get("profile"), "blockers": meta.get("blockers", [])}
    rep["n_rows"] = int(len(df))
    rep["by_corpus"] = df.groupby(["corpus", "language"]).agg(
        n=("sample_id", "size"), speakers=("speaker_id", "nunique"),
        hours=("duration_s", lambda s: round(float(s.fillna(0).sum()) / 3600, 3))).reset_index().to_dict("records")
    rep["exclusions"] = df["exclusion_reason"].fillna("(kullanılıyor)").value_counts().to_dict()
    rep["split_counts"] = df.groupby(["corpus", "split"]).size().unstack(fill_value=0).to_dict("index")
    act = df[df.split.isin(["train", "val", "calib", "test"])]
    rep["split_speakers"] = act.groupby(["corpus", "split"])["speaker_id"].nunique().unstack(fill_value=0).to_dict("index")
    cov = act.groupby(["corpus", "split", "canonical_label"]).size().unstack(fill_value=0)
    cov = cov.reindex(columns=CLASSES, fill_value=0)
    rep["class_coverage"] = {f"{c}|{s}": row.to_dict() for (c, s), row in cov.iterrows()}
    rep["missing_classes"] = {f"{c}|{s}": [k for k, v in row.items() if v == 0] for (c, s), row in cov.iterrows()
                              if (row == 0).any()}
    rep["leakage"] = leakage_report(df)
    rep["laryngo_rows"] = int(df.source_path.astype(str).str.contains("laryngo").sum())
    rep["lfs_pointer_rows"] = int((df.exclusion_reason.fillna("") == "audio:lfs_pointer").sum())
    dup = df[df.duplicate_group_id.fillna("") != ""]
    rep["duplicates"] = {"rows": int(len(dup)), "groups": int(dup.duplicate_group_id.nunique()),
                         "cross_corpus_groups": int((dup.groupby("duplicate_group_id").corpus.nunique() > 1).sum())}
    low = df[df.exclusion_reason.fillna("").str.startswith("audio:too_little_speech")]
    rep["vad_low_speech_by_label"] = low.groupby(df.original_label.astype(str)).size().to_dict()
    if "crema_d" in set(df.corpus):
        c = df[df.corpus == "crema_d"]
        agree = (c.perceived_label == c.intended_label)
        rep["crema_d_label_agreement"] = {
            "with_vote": int(c.perceived_label.notna().sum()), "agree": int(agree.sum()),
            "tie": int(c.perceived_label.fillna("").str.startswith("tie").sum())}
    if "emodb" in set(df.corpus):
        rep["emodb_legacy_match"] = legacy_emodb_check(df, legacy_emodb)
        em = df[df.corpus == "emodb"]
        rep["emodb_subsets"] = em.subset.value_counts().to_dict()
    ok = all(v["n_overlapping"] == 0 for v in rep["leakage"].values()) and rep["laryngo_rows"] == 0
    rep["passed"] = bool(ok)
    (out_dir / "audit.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    (out_dir / "audit.md").write_text(to_markdown(rep, df))
    return rep


def to_markdown(rep: dict, df: pd.DataFrame) -> str:
    L = [f"# Veri denetimi: {rep['profile']}", "",
         f"Manifest: `{rep['manifest']}` (sha256 `{str(rep['manifest_sha256'])[:16]}`), {rep['n_rows']} satır.", "",
         f"**Sonuç: {'GEÇTİ' if rep['passed'] else 'KALDI'}**", ""]
    if rep["blockers"]:
        L += ["## Eksik zorunlu kaynaklar", ""] + [f"- {b}" for b in rep["blockers"]] + [""]
    L += ["## Korpuslar", "", "| Korpus | Dil | Kayıt | Konuşmacı | Saat |", "|---|---|---:|---:|---:|"]
    L += [f"| {r['corpus']} | {r['language']} | {r['n']} | {r['speakers']} | {r['hours']} |" for r in rep["by_corpus"]]
    L += ["", "## Bölmeler (kayıt / konuşmacı)", ""]
    splits = [s for s in SPLIT_ORDER if s in df.split.unique()]
    L += ["| Korpus | " + " | ".join(splits) + " |", "|---|" + "---:|" * len(splits)]
    for c, row in rep["split_counts"].items():
        spk = rep["split_speakers"].get(c, {})
        L.append(f"| {c} | " + " | ".join(f"{row.get(s, 0)} / {spk.get(s, '-')}" for s in splits) + " |")
    L += ["", "## Sınıf kapsamı (kullanılan bölmeler)", "", "| Korpus/bölme | " + " | ".join(CLASSES) + " |",
          "|---|" + "---:|" * len(CLASSES)]
    for k, row in rep["class_coverage"].items():
        L.append(f"| {k} | " + " | ".join(str(row.get(c, 0)) for c in CLASSES) + " |")
    if rep["missing_classes"]:
        L += ["", "Eksik sınıflar (bu bölmelerde altı sınıf UAR'ı hesaplanmaz, N/A raporlanır):", ""]
        L += [f"- {k}: {', '.join(v)}" for k, v in rep["missing_classes"].items()]
    L += ["", "## Dışlamalar", "", "| Neden | Kayıt |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in rep["exclusions"].items()]
    L += ["", "## Sızıntı ve kopya kontrolleri", ""]
    for k, v in rep["leakage"].items():
        L.append(f"- {k}: bölmeler arası kesişim {v['n_overlapping']}" + (f" (ör. {v['examples'][:3]})" if v["n_overlapping"] else ""))
    L += [f"- laryngo satırı: {rep['laryngo_rows']}", f"- LFS işaretçisi: {rep['lfs_pointer_rows']}",
          f"- kopya grupları: {rep['duplicates']}"]
    if rep.get("vad_low_speech_by_label"):
        L += ["", f"VAD'nin çok az konuşma bulduğu kayıtlar (etikete göre): {rep['vad_low_speech_by_label']}"]
    if rep.get("emodb_legacy_match"):
        L += ["", f"EmoDB eski 535 eşleşmesi: {rep['emodb_legacy_match']}", f"EmoDB alt kümeleri: {rep.get('emodb_subsets')}"]
    if rep.get("crema_d_label_agreement"):
        L += ["", f"CREMA-D amaçlanan/algılanan etiket uyumu: {rep['crema_d_label_agreement']}"]
    return "\n".join(L) + "\n"
