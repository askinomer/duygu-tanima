"""Eğitim: dondurulmuş (önbellekli havuzlanmış özellik), kısmi ve tam uçtan uca fine-tune.

    python -m ser.train --config configs/v2/smoke.yaml
    python -m ser.train --config configs/v2/natural_en_de_full.yaml            # config'teki tüm tohumlar
    python -m ser.train --config configs/v2/natural_en_de_full.yaml --seed 123
    torchrun --nproc_per_node 4 -m ser.train --config ...                     # çoklu GPU (DDP)

Koşu klasörü: <runs_root>/<profil>/<ad>[/<şema etiketi>]/seed<tohum>/  (tarih değil, sabit ad;
böylece aynı config tekrar çağrılınca kaldığı yerden sürer). Davranış:
  - bitmiş koşu  -> atlanır (yeniden eğitmek için --overwrite; eski klasör yedeklenir)
  - yarım koşu   -> checkpoints/last.pt'den sürdürülür (training.resume: true)
  - config özeti farklı -> hata (sessizce ezilmez)
Test kümesine eğitimde BAKILMAZ; test değerlendirmesi ayrı komuttur (ser.evaluate).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import __version__
from .audio import AudioProcessor
from .config import Config, load_config, parse_overrides
from .data.manifest import file_sha256, manifest_path, read_manifest
from .datasets import (BalancedSampler, EvalWaveDataset, TrainWaveDataset, aggregate_windows, class_weights,
                       collate_waves)
from .device import describe_device, peak_memory_gb, select_device, select_precision, synchronize
from .metrics import breakdown, compute, selection_score
from .models import (SERModel, WLSHead, backbone_checksum, load_backbone, param_groups, set_trainable)
from .runtime import FORMAT
from .schemes import select

MODES = {"frozen", "partial", "full_finetune"}


# ---------------------------------------------------------------------------------------
# yardımcılar
# ---------------------------------------------------------------------------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def dist_info() -> tuple[int, int, bool]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    return rank, world, world > 1


def environment(device) -> dict:
    import importlib.metadata as md
    pk = {}
    for name in ("torch", "torchaudio", "transformers", "numpy", "scipy", "librosa", "soundfile", "pandas",
                 "scikit-learn", "silero-vad", "audb", "PyYAML"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return {"python": sys.version, "platform": platform.platform(), "host": platform.node(),
            "device": describe_device(device), "packages": pk, "ser_version": __version__,
            "time_utc": datetime.now(timezone.utc).isoformat()}


def save_atomic(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_dir_for(cfg: Config, seed: int, tag: str) -> Path:
    base = cfg.path("runs_root") / cfg["profile"] / cfg.name
    if tag != "deploy":
        base = base / tag
    return base / f"seed{seed}"


def prepare_run_dir(rd: Path, cfg_hash: str, overwrite: bool, resume: bool) -> str:
    """-> 'new' | 'resume' | 'finished'."""
    st_p = rd / "status.json"
    if rd.exists() and overwrite:
        bak = rd.with_name(rd.name + ".old-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        shutil.move(str(rd), str(bak))
        print(f"[koşu] eski klasör yedeklendi: {bak}")
    if st_p.exists():
        st = json.loads(st_p.read_text())
        if st.get("config_hash") != cfg_hash:
            raise RuntimeError(f"{rd} farklı bir config ile üretilmiş ({st.get('config_hash')} != {cfg_hash}). "
                               "Bilerek yeniden eğitmek için --overwrite kullanın.")
        if st.get("state") == "finished":
            return "finished"
        if (rd / "checkpoints" / "last.pt").exists():
            if not resume:
                raise RuntimeError(f"{rd} yarım kalmış; sürdürmek için training.resume: true, sıfırdan için --overwrite.")
            return "resume"
    return "new"


# ---------------------------------------------------------------------------------------
# ortak eğitim döngüsü durumu
# ---------------------------------------------------------------------------------------
class EarlyStop:
    def __init__(self, patience: int):
        self.patience, self.best, self.bad, self.best_epoch = patience, -math.inf, 0, -1

    def step(self, score: float, epoch: int) -> bool:
        """True = yeni en iyi."""
        if score > self.best + 1e-9:
            self.best, self.bad, self.best_epoch = score, 0, epoch
            return True
        self.bad += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad >= self.patience

    def state(self):
        return {"best": self.best, "bad": self.bad, "best_epoch": self.best_epoch}

    def load(self, s):
        self.best, self.bad, self.best_epoch = s["best"], s["bad"], s["best_epoch"]


def eval_frame(df: pd.DataFrame, logits: np.ndarray, classes) -> pd.DataFrame:
    out = df[["sample_id", "corpus", "language", "speaker_id", "y"]].copy().rename(columns={"y": "y_true"})
    out["y_pred"] = logits.argmax(1)
    for i, c in enumerate(classes):
        out[f"logit_{c}"] = logits[:, i]
    return out


def summarize(ev: pd.DataFrame, classes) -> dict:
    score, per = selection_score(ev, classes)
    return {"selection": score, "per_corpus_uar": per, "overall": compute(ev.y_true, ev.y_pred, classes),
            "by_corpus": breakdown(ev, classes, "corpus"), "by_language": breakdown(ev, classes, "language")}


# ---------------------------------------------------------------------------------------
# Dondurulmuş gövde: havuzlanmış özellik deposu üzerinde başlık
# ---------------------------------------------------------------------------------------
def _layer_sel(cfg, L: int) -> list[int]:
    spec = cfg["features"].get("layers", "all")
    if spec in (None, "all"):
        return list(range(L))
    if isinstance(spec, str) and "-" in spec:
        a, b = map(int, spec.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in spec]


def train_frozen(cfg, parts, classes, rd: Path, seed: int, state: str, device, log) -> dict:
    from .features import FeatureStore, aug_ids_of, extract, store_key
    df_all, meta = read_manifest(manifest_path(cfg))
    ids = sorted(set().union(*[set(p.sample_id) for p in parts.values()]))
    key, _ = store_key(cfg, meta, ids, backbone_checksum(cfg.path("backbone")), aug_ids_of(parts, cfg))
    root = cfg.path("cache_root") / "features" / key
    if not (root / "meta.json").exists() or not np.load(root / "done.npy").all():
        log(f"[özellik] depo eksik, çıkarılıyor: {root}")
        extract(cfg)
    st = FeatureStore.open(root, key)
    idx = st.index.copy()
    split_of = {sid: k for k, p in parts.items() for sid in p.sample_id}
    idx["split"] = idx.sample_id.map(split_of)  # bölme, şemadan (depoda saklanmaz)
    L_all = st.feats.shape[1]
    layers = _layer_sel(cfg, L_all)
    tr = np.where(idx.split.values == "train")[0]
    tr_clean = np.where((idx.split.values == "train") & (idx.variant.values == "clean"))[0]
    va = np.where((idx.split.values == "val") & (idx.variant.values == "clean"))[0]
    # z-skor istatistikleri YALNIZ eğitim (temiz) girişlerinden, parça parça (RAM kopyası yok)
    s1 = np.zeros((len(layers), st.feats.shape[2]))
    s2 = np.zeros_like(s1)
    for c in range(0, len(tr_clean), 2048):
        x = np.asarray(st.feats[np.sort(tr_clean[c:c + 2048])][:, layers], dtype=np.float64)
        s1 += x.sum(0)
        s2 += (x ** 2).sum(0)
    n = len(tr_clean)
    mu = (s1 / n).astype(np.float32)
    sd = (np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0)) + 1e-5).astype(np.float32)
    lab = {sid: y for p in parts.values() for sid, y in zip(p.sample_id, p.y)}
    corp = {sid: c for p in parts.values() for sid, c in zip(p.sample_id, p.corpus)}
    y_tr = np.array([lab[s] for s in idx.sample_id.values[tr]])
    c_tr = np.array([corp[s] for s in idx.sample_id.values[tr]])
    t = cfg["training"]
    head = WLSHead(len(layers), st.feats.shape[2], len(classes), t["hidden"], tuple(t["dropout"])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=t["head_learning_rate"], weight_decay=t["weight_decay"])
    cw = class_weights(y_tr, len(classes), t["class_weight"], t["class_weight_clip"])
    crit = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)
    sampler = BalancedSampler(c_tr, t.get("epoch_size") or len(tr), seed, t["sampling"], t["source_temperature"])
    mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
    bs = int(t["microbatch_size"]) if str(t["microbatch_size"]).isdigit() else 64
    stopper = EarlyStop(t["patience"])
    start_epoch = 0
    if state == "resume":
        ck = torch.load(rd / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        stopper.load(ck["stopper"])
        set_rng_state(ck["rng"])
        start_epoch = ck["epoch"] + 1
        log(f"[sürdür] epoch {start_epoch}'dan devam")

    def feats(rows):
        rows = np.sort(rows)
        x = torch.from_numpy(np.asarray(st.feats[rows][:, layers], dtype=np.float32)).to(device)
        return (x - mu_t) / sd_t, rows

    val_df = parts["val"]
    pos = {s: i for i, s in enumerate(val_df.sample_id)}

    def evaluate_val():
        head.eval()
        logits = []
        with torch.no_grad():
            for c in range(0, len(va), 1024):
                x, rows = feats(va[c:c + 1024])
                logits.append(head(x).float().cpu().numpy())
        wl = np.concatenate(logits)
        wins = pd.DataFrame({"utt": [pos[s] for s in idx.sample_id.values[np.sort(va)]],
                             "a": idx.a.values[np.sort(va)], "b": idx.b.values[np.sort(va)]})
        return aggregate_windows(wl, wins, len(val_df))

    for epoch in range(start_epoch, t["max_epochs"]):
        t0 = time.time()
        head.train()
        sampler.set_epoch(epoch)
        order = sampler.indices()
        tot = 0.0
        for b in range(0, len(order), bs):
            rows = tr[order[b:b + bs]]
            x = torch.from_numpy(np.asarray(st.feats[np.sort(rows)][:, layers], dtype=np.float32)).to(device)
            yy = torch.from_numpy(y_tr[order[b:b + bs]][np.argsort(rows, kind="stable")]).to(device)
            loss = crit(head((x - mu_t) / sd_t), yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if t["grad_clip"]:
                nn.utils.clip_grad_norm_(head.parameters(), t["grad_clip"])
            opt.step()
            tot += loss.item() * len(rows)
        ev = eval_frame(val_df, evaluate_val(), classes)
        sm = summarize(ev, classes)
        improved = stopper.step(sm["selection"], epoch)
        rec = {"epoch": epoch, "train_loss": tot / max(len(order), 1), "val_selection": sm["selection"],
               "val_per_corpus_uar": sm["per_corpus_uar"], "val_uar_pooled": sm["overall"]["uar"],
               "seconds": round(time.time() - t0, 2)}
        log(json.dumps(rec), history=rec)
        if improved:
            art = _artifact(cfg, classes, "frozen", layers, head_state={k: v.cpu() for k, v in head.state_dict().items()},
                            norm="zscore", mu=mu, sd=sd, seed=seed, epoch=epoch, val=sm, meta=meta)
            save_atomic(art, rd / "checkpoints" / "best.pt")
            ev.to_csv(rd / "val_predictions.csv", index=False)
        save_atomic({"head": head.state_dict(), "opt": opt.state_dict(), "stopper": stopper.state(),
                     "rng": rng_state(), "epoch": epoch}, rd / "checkpoints" / "last.pt")
        write_json({"state": "running", "epoch": epoch, "best": stopper.state(), "config_hash": cfg.hash()},
                   rd / "status.json")
        if stopper.stop:
            log(f"[erken durdurma] epoch {epoch}, en iyi {stopper.best_epoch}")
            break
    return {"best": stopper.state(), "layers": layers, "feature_store": str(root)}


# ---------------------------------------------------------------------------------------
# Kısmi / tam fine-tune: dalga formundan gerçek gövde forward'ı
# ---------------------------------------------------------------------------------------
def probe_microbatch(model, device, win_s, autocast_dtype, scaler_needed, candidates=(32, 16, 8, 4, 2, 1)):
    if device.type != "cuda":
        return 2
    n = int(win_s * 16000)
    for mb in candidates:
        try:
            torch.cuda.empty_cache()
            x = torch.randn(mb, n, device=device)
            with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss = model(x).float().logsumexp(-1).mean()
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            return mb
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            continue
    raise RuntimeError("microbatch 1 bile sığmadı; gradient_checkpointing veya daha kısa pencere deneyin")


def train_wave(cfg, parts, classes, rd: Path, seed: int, state: str, device, log, dist) -> dict:
    rank, world, is_dist = dist
    t = cfg["training"]
    b = cfg["backbone"]
    mode = t["mode"]
    df_all, meta = read_manifest(manifest_path(cfg))
    backbone = load_backbone(cfg.path("backbone"), b.get("layerdrop", 0.0), b.get("mask_time_prob", 0.0),
                             b.get("hf_overrides"))
    model = SERModel(backbone, len(classes), t["hidden"], tuple(t["dropout"]), norm="layernorm",
                     layers=_layer_sel(cfg, backbone.config.num_hidden_layers + 1))
    scope = b.get("trainable_scope", "all" if mode == "full_finetune" else "top:2")
    rep = set_trainable(model, scope)
    if mode == "full_finetune" and not rep["backbone_fully_trainable"]:
        raise RuntimeError(f"mode=full_finetune ama gövdede donmuş parametre var: {rep}")
    if mode == "partial" and rep["backbone_fully_trainable"]:
        raise RuntimeError("mode=partial ama tüm gövde açık; trainable_scope'u kontrol edin")
    write_json(rep, rd / "trainable_params.json")
    log(f"[parametre] gövde {rep['backbone_trainable']:,}/{rep['backbone_total']:,} eğitilebilir; tam={rep['backbone_fully_trainable']}")
    if t.get("gradient_checkpointing"):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    ac_dtype, need_scaler, prec_name = select_precision(t["precision"], device)
    win_s, hop_s = cfg["audio"]["max_window_seconds"], cfg["audio"]["window_hop_seconds"]
    mb = t["microbatch_size"]
    if mb == "auto":
        model.train()
        mb = probe_microbatch(model, device, win_s, ac_dtype, need_scaler)
    mb = int(mb)
    accum = max(1, int(t["effective_batch_size"]) // (mb * world))
    log(f"[ayar] cihaz {device}, hassasiyet {prec_name}, microbatch {mb} x birikim {accum} x {world} süreç "
        f"= etkili {mb * accum * world}")

    tr_df, va_df = parts["train"], parts["val"]
    from .augment import Augmenter
    aug = Augmenter(cfg["augment"]) if cfg["augment"].get("enabled") else None
    train_ds = TrainWaveDataset(tr_df, win_s, seed, aug)
    sampler = BalancedSampler(tr_df.corpus.values, t.get("epoch_size") or len(tr_df), seed, t["sampling"],
                              t["source_temperature"], rank, world)
    nw = t["num_workers"]
    nw = (min(8, (os.cpu_count() or 2) - 1) if device.type == "cuda" else 0) if nw == "auto" else int(nw)
    loader_kw = dict(num_workers=nw, collate_fn=collate_waves, pin_memory=device.type == "cuda",
                     persistent_workers=False)
    steps_per_epoch = math.ceil(len(sampler) / mb / accum)
    total_steps = steps_per_epoch * t["max_epochs"]
    groups = param_groups(model, t["backbone_learning_rate"], t["head_learning_rate"], t["weight_decay"],
                          t.get("layerwise_lr_decay", 1.0))
    opt = torch.optim.AdamW(groups)
    warm = max(1, int(t.get("warmup_ratio", 0.05) * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total_steps, 1)))))
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler)
    cw = class_weights(tr_df.y.values, len(classes), t["class_weight"], t["class_weight_clip"])
    cw = cw.to(device) if cw is not None else None
    net = model
    if is_dist:
        from torch.nn.parallel import DistributedDataParallel as DDP
        net = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
                  find_unused_parameters=mode == "partial")
    stopper = EarlyStop(t["patience"])
    start_epoch, skip_micro, global_step = 0, 0, 0
    if state == "resume":
        ck = torch.load(rd / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_trainable"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        stopper.load(ck["stopper"])
        set_rng_state(ck["rng"])
        start_epoch, skip_micro, global_step = ck["epoch"], ck["micro_in_epoch"], ck["global_step"]
        if ck.get("epoch_done"):
            start_epoch, skip_micro = ck["epoch"] + 1, 0
        log(f"[sürdür] epoch {start_epoch}, epoch içi microbatch {skip_micro}, adım {global_step}")

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

    def trainable_state():
        sd = model.state_dict()
        keep = set(trainable_names) | {k for k in sd if not k.startswith("backbone.")}
        return {k: v.detach().cpu() for k, v in sd.items() if k in keep}

    def save_last(epoch, micro, epoch_done):
        if rank != 0:
            return
        save_atomic({"model_trainable": trainable_state(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict() if need_scaler else None, "stopper": stopper.state(),
                     "rng": rng_state(), "epoch": epoch, "micro_in_epoch": micro, "epoch_done": epoch_done,
                     "global_step": global_step, "microbatch": mb, "accum": accum},
                    rd / "checkpoints" / "last.pt")

    def evaluate_val():
        model.eval()
        ds = EvalWaveDataset(va_df, win_s, hop_s)
        dl = torch.utils.data.DataLoader(ds, batch_size=max(1, mb * 2), shuffle=False, **loader_kw)
        out = np.zeros((len(ds), len(classes)), dtype=np.float32)
        with torch.no_grad():
            for x, m, _, j in dl:
                x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=ac_dtype, enabled=ac_dtype is not None):
                    z = model(x, m if x.shape[0] > 1 else None)
                out[j.numpy()] = z.float().cpu().numpy()
        return aggregate_windows(out, ds.wins, len(va_df))

    ck_every = int(t.get("checkpoint_every_steps") or 0)
    for epoch in range(start_epoch, t["max_epochs"]):
        model.train()
        if mode == "partial":  # donmuş alt katmanlarda dropout/maskeleme kapalı
            model.backbone.eval()
            for i in range(backbone.config.num_hidden_layers):
                if any(p.requires_grad for p in backbone.encoder.layers[i].parameters()):
                    backbone.encoder.layers[i].train()
        train_ds.set_epoch(epoch)
        sampler.set_epoch(epoch, skip_micro * mb)
        dl = torch.utils.data.DataLoader(train_ds, batch_size=mb, sampler=sampler, drop_last=False, **loader_kw)
        t0, seen, tot, micro = time.time(), 0, 0.0, skip_micro
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for x, m, yy, _ in dl:
            x, m, yy = x.to(device, non_blocking=True), m.to(device, non_blocking=True), yy.to(device)
            sync_now = (micro + 1) % accum == 0
            ctx = net.no_sync() if is_dist and not sync_now else _null()
            with ctx:
                with torch.autocast(device.type, dtype=ac_dtype, enabled=ac_dtype is not None):
                    logits = net(x, m)
                loss = F.cross_entropy(logits.float(), yy, weight=cw) / accum
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"sonlu olmayan kayıp (epoch {epoch}, adım {global_step})")
                scaler.scale(loss).backward()
            micro += 1
            seen += len(yy)
            tot += loss.item() * accum * len(yy)
            if sync_now:
                scaler.unscale_(opt)
                if t["grad_clip"]:
                    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], t["grad_clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_step += 1
                if global_step % 20 == 0 and rank == 0:
                    el = time.time() - t0
                    rate = seen / max(el, 1e-9)
                    left = (len(sampler) - micro * mb) / max(rate, 1e-9)
                    log(f"  ep{epoch} adım {global_step} kayıp {tot / max(seen, 1):.4f} {rate:.1f} örnek/sn "
                        f"epoch ETA {left / 60:.1f} dk, VRAM {peak_memory_gb(device)} GB")
                if ck_every and global_step % ck_every == 0:
                    save_last(epoch, micro, False)
        skip_micro = 0
        synchronize(device)
        if is_dist:
            torch.distributed.barrier()
        if rank == 0:
            ev = eval_frame(va_df, evaluate_val(), classes)
            sm = summarize(ev, classes)
            improved = stopper.step(sm["selection"], epoch)
            el = time.time() - t0
            rec = {"epoch": epoch, "train_loss": tot / max(seen, 1), "val_selection": sm["selection"],
                   "val_per_corpus_uar": sm["per_corpus_uar"], "val_uar_pooled": sm["overall"]["uar"],
                   "seconds": round(el, 1), "samples_per_s": round(seen / max(el, 1e-9), 2),
                   "peak_mem_gb": peak_memory_gb(device), "lr_head": opt.param_groups[0]["lr"]}
            log(json.dumps(rec), history=rec)
            if improved:
                art = _artifact(cfg, classes, mode, model.layers, model_delta=trainable_state(), norm="layernorm",
                                seed=seed, epoch=epoch, val=sm, meta=meta, trainable=rep)
                save_atomic(art, rd / "checkpoints" / "best.pt")
                ev.to_csv(rd / "val_predictions.csv", index=False)
            save_last(epoch, micro, True)
            write_json({"state": "running", "epoch": epoch, "global_step": global_step, "best": stopper.state(),
                        "config_hash": cfg.hash()}, rd / "status.json")
        stop = torch.tensor([1 if (rank == 0 and stopper.stop) else 0], device=device)
        if is_dist:
            torch.distributed.broadcast(stop, 0)
        if stop.item():
            log(f"[erken durdurma] epoch {epoch}, en iyi {stopper.best_epoch}")
            break
    return {"best": stopper.state(), "microbatch": mb, "accum": accum, "precision": prec_name,
            "trainable": {k: rep[k] for k in ("backbone_total", "backbone_trainable", "backbone_fully_trainable")}}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _artifact(cfg, classes, mode, layers, *, norm, seed, epoch, val, meta, head_state=None, model_delta=None,
              mu=None, sd=None, trainable=None) -> dict:
    bb_path = cfg.path("backbone")
    from .config import project_root
    try:
        bb_ref = str(bb_path.relative_to(project_root()))
    except ValueError:
        bb_ref = str(bb_path)
    t = cfg["training"]
    return {"format": FORMAT, "mode": mode, "classes": list(classes), "label_space": cfg["split"]["label_space"],
            "layers": list(layers), "hidden": t["hidden"], "dropout": list(t["dropout"]), "norm": norm,
            "mu": mu, "sd": sd, "head_state": head_state, "model_delta": model_delta,
            "backbone": {"path": bb_ref, "checksum": backbone_checksum(bb_path)},
            "preprocessing": meta.get("preprocessing"), "preprocessing_hash": meta.get("preprocessing_hash"),
            "manifest_sha256": meta.get("manifest_sha256"), "config_hash": cfg.hash(), "config_name": cfg.name,
            "profile": cfg["profile"], "seed": seed, "epoch": epoch,
            "audio": {k: cfg["audio"][k] for k in ("max_window_seconds", "window_hop_seconds", "min_speech_seconds",
                                                   "vad", "vad_threshold", "vad_margin_seconds", "max_input_seconds")},
            "val": {"selection": val["selection"], "per_corpus_uar": val["per_corpus_uar"]},
            "trainable": trainable, "created_utc": datetime.now(timezone.utc).isoformat()}


# ---------------------------------------------------------------------------------------
def run_one(cfg: Config, seed: int, args) -> Path | None:
    rank, world, is_dist = dist_info()
    t = cfg["training"]
    if t["mode"] not in MODES:
        raise ValueError(f"training.mode {t['mode']} ∉ {MODES}")
    if is_dist and not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = select_device(args.device or cfg["backbone"]["device"], cfg["backbone"]["require_accelerator"])
    mp = manifest_path(cfg)
    if not mp.exists():
        raise FileNotFoundError(f"manifest yok: {mp}. Önce: python -m ser.data prepare --config {cfg.source}")
    df, meta = read_manifest(mp)
    if meta.get("blockers"):
        print(f"[UYARI] profil eksik veriyle hazırlanmış: {meta['blockers']}")
    parts, classes, tag = select(df, cfg)
    if len(parts["train"]) == 0 or len(parts["val"]) == 0:
        raise RuntimeError(f"boş eğitim/doğrulama kümesi: { {k: len(v) for k, v in parts.items()} }")
    rd = run_dir_for(cfg, seed, tag)
    cfg_hash = cfg.hash()
    state = prepare_run_dir(rd, cfg_hash, args.overwrite and rank == 0, t["resume"]) if rank == 0 else "new"
    if is_dist:
        obj = [state]
        torch.distributed.broadcast_object_list(obj, 0)
        state = obj[0]
        if state == "resume" and rank != 0:
            pass
    if state == "finished":
        print(f"[koşu] {rd} zaten bitmiş; atlanıyor (yeniden için --overwrite)")
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    hist_f = rd / "history.jsonl"
    log_f = open(rd / "train.log", "a") if rank == 0 else None

    def log(msg, history=None):
        if rank != 0:
            return
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()
        if history is not None:
            with open(hist_f, "a") as f:
                f.write(json.dumps(history, default=_json_default) + "\n")

    if rank == 0 and state == "new":
        (rd / "config.yaml").write_text(cfg.to_yaml())
        write_json(environment(device), rd / "environment.json")
        sp = pd.concat([p.assign(run_split=k)[["sample_id", "corpus", "speaker_id", "run_split", "label"]]
                        for k, p in parts.items()])
        sp.to_csv(rd / "splits.csv", index=False)
        write_json({"state": "running", "epoch": -1, "config_hash": cfg_hash, "tag": tag}, rd / "status.json")
    log(f"[koşu] {rd} ({state}); şema {tag}; " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))
    log("[korpus x sınıf, eğitim] " + json.dumps(parts["train"].groupby(["corpus", "label"]).size().unstack(fill_value=0).to_dict("index")))
    t0 = time.time()
    try:
        if t["mode"] == "frozen":
            info = train_frozen(cfg, parts, classes, rd, seed, state, device, log)
        else:
            info = train_wave(cfg, parts, classes, rd, seed, state, device, log, (rank, world, is_dist))
    except BaseException as e:  # Ctrl+C dahil: durum dosyasına yazılır, last.pt'den sürdürülebilir
        if rank == 0:
            st = json.loads((rd / "status.json").read_text())
            st.update(state="interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                      error=f"{type(e).__name__}: {e}")
            write_json(st, rd / "status.json")
        raise
    if rank == 0:
        gpu_h = (time.time() - t0) / 3600 * (world if device.type == "cuda" else 0)
        best = torch.load(rd / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        if not t.get("keep_last_checkpoint", False):
            # bitmiş koşuda sürdürme gerekmez; tam fine-tune'da last.pt (ağırlık + AdamW) ~4 GB tutar
            (rd / "checkpoints" / "last.pt").unlink(missing_ok=True)
        files = {p.name: file_sha256(p) for p in sorted(rd.rglob("*")) if p.is_file() and p.suffix in (".pt", ".csv", ".yaml")}
        write_json(files, rd / "checksums.json")
        write_json({"state": "finished", "config_hash": cfg_hash, "tag": tag, "best_epoch": best["epoch"],
                    "val_selection": best["val"]["selection"], "info": info,
                    "train_hours": round((time.time() - t0) / 3600, 3), "gpu_hours": round(gpu_h, 3)},
                   rd / "status.json")
        write_model_card(rd, cfg, best, parts, info)
        log(f"[bitti] en iyi epoch {best['epoch']}, doğrulama seçim skoru {best['val']['selection']:.4f}")
        log_f.close()
    if is_dist:
        torch.distributed.barrier()
    return rd


def write_model_card(rd: Path, cfg, best: dict, parts, info):
    t = cfg["training"]
    lines = [f"# Model kartı: {cfg.name} (tohum {best['seed']})", "",
             "Sesten **algılanan** duygu tahmini (İngilizce/Almanca). Kişinin gerçek iç durumunu ölçmez; "
             "oyunculu veride eğitilen modellerin doğal konuşmaya aktarımı sınırlıdır.", "",
             f"- Mod: `{best['mode']}`; sınıflar: {', '.join(best['classes'])}",
             f"- Gövde: `{best['backbone']['path']}` (ağırlık sha256 `{best['backbone']['checksum']['weights_sha256'][:16]}`)",
             f"- Ön işleme: `{best['preprocessing_hash']}`; manifest sha256 `{str(best['manifest_sha256'])[:16]}`",
             f"- Config özeti `{best['config_hash']}`; en iyi epoch {best['epoch']}",
             f"- Seçim ölçütü: {t['selection_metric']} = {best['val']['selection']:.4f}",
             f"- Korpus bazlı doğrulama UAR: {json.dumps({k: round(v, 4) for k, v in best['val']['per_corpus_uar'].items()})}",
             f"- Eğitim/doğrulama/kalibrasyon/test kayıt sayıları: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()),
             f"- Ek bilgi: {json.dumps(info, default=str)[:600]}", "",
             "Test sonuçları ve kalibrasyon bu kartta değil; `python -m ser.calibrate` ve "
             "`python -m ser.evaluate --split test` çıktılarına bakın.", ""]
    (rd / "model_card.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.train")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="yalnız bu tohum (varsayılan: config'teki tüm tohumlar)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true", help="var olan koşuyu yedekleyip sıfırdan başlat")
    ap.add_argument("--set", nargs="*", default=[], help="config üzerine yaz: training.max_epochs=3 ...")
    args = ap.parse_args(argv)
    import signal

    def _term(signum, frame):  # SIGTERM -> KeyboardInterrupt: durum "interrupted", last.pt'den sürdürülür
        raise KeyboardInterrupt(f"sinyal {signum}")
    signal.signal(signal.SIGTERM, _term)
    cfg = load_config(args.config, parse_overrides(args.set))
    seeds = [args.seed] if args.seed is not None else list(cfg["training"]["seeds"])
    for s in seeds:
        run_one(cfg, s, args)


if __name__ == "__main__":
    main()
