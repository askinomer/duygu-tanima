"""Veri hazırlığı: adaptör -> ortak AudioProcessor -> işlenmiş 16 kHz PCM + v2 manifest.

Kesintiye dayanıklı: her korpusun işlenmiş kayıtları `_index/<corpus>.jsonl` dosyasına satır satır
yazılır; tekrar çağrıda tamamlananlar atlanır. Eski data/metadata.csv'ye dokunulmaz.
"""
from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio import AudioProcessor, pcm16_sha256, write_pcm16
from ..labels import LABEL_POLICY_VERSION, canonical
from .adapters import REGISTRY, get_adapter
from .adapters.base import is_lfs_pointer
from .manifest import COLUMNS, file_sha256, manifest_path, write_manifest
from .sources import load_sources
from .splits import assign_deploy_splits, assign_duplicates, assign_groups

_AP: AudioProcessor | None = None


def _init_worker(audio_cfg: dict, threads: int):
    global _AP
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass
    _AP = AudioProcessor(**audio_cfg)


def _process_one(job: dict) -> dict:
    src = Path(job["source_path"])
    out = {"sample_id": job["sample_id"]}
    if not src.exists():
        return {**out, "status": "missing_file"}
    if is_lfs_pointer(src):
        return {**out, "status": "lfs_pointer"}
    out["source_sha256"] = file_sha256(src)
    y, rep = _AP.process(src, channel=job.get("channel"), enforce_max=False, min_speech=job["min_speech"])
    out.update(sample_rate=rep.sample_rate_in, duration_s=rep.duration_s, speech_seconds=rep.speech_seconds,
               used_seconds=rep.used_seconds, quality_flags="|".join(rep.flags), status=rep.status,
               vad_trim=list(rep.trim_s))
    if rep.status == "ok":
        dst = Path(job["audio_path"])
        write_pcm16(dst, y)
        out["canonical_pcm_sha256"] = pcm16_sha256(y)
    return out


def resolve_duplicate_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Birebir aynı ses (kanonik PCM) farklı etiket taşıyorsa hepsi dışlanır (etiket çelişkisi);
    aynı etiketliyse ilki tutulur, diğerleri `duplicate_of:<id>` ile dışlanır. Grup kimliği korunur,
    böylece kopyalar yine aynı bölmeye düşer."""
    df = df.copy()
    for gid, sub in df[df.duplicate_group_id.fillna("") != ""].groupby("duplicate_group_id"):
        live = sub[sub.exclusion_reason.isna()]
        labels = set(live.canonical_label.dropna())
        if len(labels) > 1:
            df.loc[live.index, "exclusion_reason"] = f"duplicate_label_conflict:{'/'.join(sorted(labels))}"
        elif len(live) > 1:
            keep = live.sample_id.sort_values().iloc[0]
            df.loc[live.index[live.sample_id != keep], "exclusion_reason"] = f"duplicate_of:{keep}"
    return df


def _safe(sid: str) -> str:
    return sid.replace(":", "__").replace("/", "_")


def _pick_limit(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Duman testi için: konuşmacı ve etiketlere yayılan, tohumla sabit küçük alt küme."""
    if not n or n >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"i": range(len(rows)), "spk": [r["speaker_id"] for r in rows],
                       "lab": [str(r.get("_label_for_canon", r.get("original_label"))) for r in rows]})
    df = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    df["rank"] = df.groupby(["spk", "lab"]).cumcount()
    pick = df.sort_values(["rank"], kind="stable").head(n)["i"].tolist()
    return [rows[i] for i in sorted(pick)]


def prepare(cfg, *, sources_path: Path | None = None, workers: int | None = None,
            overwrite: bool = False) -> Path:
    t0 = time.time()
    out_manifest = manifest_path(cfg)
    if out_manifest.exists() and not overwrite:
        raise FileExistsError(f"{out_manifest} zaten var. Bilerek yeniden üretmek için --overwrite "
                              "(eski dosya zaman damgasıyla yedeklenir).")
    sources = load_sources(sources_path)
    ap = AudioProcessor.from_config(cfg)
    phash = ap.signature_hash()
    audio_dir = cfg.path("cache_root") / "audio" / phash
    index_dir = audio_dir / "_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / "preprocessing.json").write_text(json.dumps(ap.signature(), indent=2))
    min_speech_train = float(cfg["audio"].get("min_speech_seconds_train", 0.3))

    all_rows, blockers, source_report = [], [], {}
    for key, dcfg in cfg["datasets"].items():
        if not (dcfg or {}).get("enabled", False):
            continue
        entry = dict(sources.get(key, {}))
        entry.update(dcfg or {})
        if key not in REGISTRY:
            st = entry.get("access_status", "not_selected")
            source_report[key] = {"status": st, "detail": "importer yok (arşiv yapısı doğrulanmadı)"}
            if entry.get("required"):
                blockers.append(f"{key}: importer yok")
            continue
        ad = get_adapter(key, entry, cfg.path("data_root"))
        status, detail = ad.status()
        source_report[key] = {"status": status, "detail": detail}
        if status != "available":
            msg = f"{key}: {status} ({detail})"
            print(f"[atlandı] {msg}")
            if entry.get("required"):
                blockers.append(msg)
            continue
        rows = ad.discover()
        if entry.get("limit"):
            rows = _pick_limit(rows, int(entry["limit"]), cfg["seed"])
        print(f"[{key}] {len(rows)} kayıt bulundu ({detail})")
        source_report[key].update(n_found=len(rows), version=ad.version, license=ad.license_id)
        for r in rows:
            r["_key"] = key
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("Hiç kullanılabilir kaynak yok. `python -m ser.data status` ile durumu görün.")

    # -- ses işleme (paralel, kaldığı yerden) -------------------------------------
    done: dict[str, dict] = {}
    for f in index_dir.glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["sample_id"]] = d
    jobs = []
    for r in all_rows:
        r["audio_path"] = str(audio_dir / r["corpus"] / f"{_safe(r['sample_id'])}.wav")
        prev = done.get(r["sample_id"])
        if prev and (prev.get("status") != "ok" or Path(r["audio_path"]).exists()):
            continue
        jobs.append({"sample_id": r["sample_id"], "source_path": str(r["source_path"]),
                     "channel": r.get("channel"), "audio_path": r["audio_path"], "min_speech": min_speech_train,
                     "corpus": r["corpus"]})
    n_cpu = os.cpu_count() or 2
    workers = max(1, min(16, n_cpu - 1)) if workers is None else workers
    print(f"[ses] {len(jobs)} kayıt işlenecek ({len(done)} önceden tamam), {workers} işçi, ön işleme {phash}")
    audio_cfg = dict(cfg["audio"])
    handles = {}
    try:
        if jobs:
            if workers == 0:  # süreç havuzu olmadan (testler, hata ayıklama)
                _init_worker(audio_cfg, os.cpu_count() or 1)
                results = map(_process_one, jobs)
                ex = None
            else:
                ex = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(audio_cfg, 1))
                results = ex.map(_process_one, jobs, chunksize=8)
            try:
                for i, res in enumerate(results):
                    corpus = jobs[i]["corpus"]
                    if corpus not in handles:
                        handles[corpus] = open(index_dir / f"{corpus}.jsonl", "a")
                    handles[corpus].write(json.dumps(res) + "\n")
                    done[res["sample_id"]] = res
                    if (i + 1) % 500 == 0:
                        handles[corpus].flush()
                        el = time.time() - t0
                        print(f"  {i + 1}/{len(jobs)}  {el / 60:.1f} dk, ETA {(len(jobs) - i - 1) * el / (i + 1) / 60:.1f} dk",
                              flush=True)
            finally:
                if ex is not None:
                    ex.shutdown()
    finally:
        for h in handles.values():
            h.close()

    # -- manifest satırları --------------------------------------------------------
    recs = []
    for r in all_rows:
        d = done.get(r["sample_id"], {})
        row = {c: r.get(c) for c in COLUMNS}
        row["_benchmark_only"] = bool(r.get("_benchmark_only", False))
        row["source_path"] = _rel(Path(r["source_path"]), cfg.path("data_root"))
        row.update({k: d.get(k) for k in ("source_sha256", "canonical_pcm_sha256", "sample_rate",
                                           "duration_s", "speech_seconds", "used_seconds", "quality_flags")})
        lab_in = r["_label_for_canon"] if "_label_for_canon" in r else r.get("original_label")
        canon, reason = canonical(lab_in) if lab_in is not None else (None, "no_usable_label")
        if r.get("_benchmark_only"):
            canon, reason = (lab_in, None) if lab_in else (None, f"label_not_in_benchmark:{r.get('original_label')}")
        row["canonical_label"] = canon
        row["label_policy"] = LABEL_POLICY_VERSION if not r.get("_benchmark_only") else "iemocap4-v1"
        st = d.get("status", "not_processed")
        excl = r.get("_excluded") or (None if st == "ok" else f"audio:{st}") or reason
        row["exclusion_reason"] = excl
        row["preprocessing_hash"] = phash
        row["group_id"] = None
        recs.append(row)
    df = pd.DataFrame(recs)
    df = assign_duplicates(df)
    df = resolve_duplicate_labels(df)
    df = assign_groups(df)
    df = assign_deploy_splits(df, cfg, seed=int(cfg["split"].get("seed", 2026)))
    df = df.drop(columns=["_benchmark_only"])

    if out_manifest.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_manifest.rename(out_manifest.with_name(f"manifest.{stamp}.csv"))
        mp = out_manifest.with_suffix(".meta.json")
        if mp.exists():
            mp.rename(out_manifest.with_name(f"manifest.{stamp}.meta.json"))
    meta = write_manifest(df, out_manifest, {
        "profile": cfg["profile"], "config": str(cfg.source) if cfg.source else None,
        "created_utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
        "label_policy": LABEL_POLICY_VERSION, "preprocessing": ap.signature(), "preprocessing_hash": phash,
        "audio_dir": str(audio_dir), "sources": source_report, "blockers": blockers,
        "min_speech_seconds_train": min_speech_train, "seconds": round(time.time() - t0, 1),
    })
    print(f"[manifest] {out_manifest}  ({meta['n_rows']} satır, sha {meta['manifest_sha256'][:12]})")
    if blockers:
        print("[UYARI] Zorunlu kaynak(lar) eksik, profil EKSİK:\n  " + "\n  ".join(blockers))
    return out_manifest


def _rel(p: Path, base: Path) -> str:
    try:
        return str(p.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(p)
