"""Küçük rastgele gövde + sentetik korpusla uçtan uca: hazırla -> denetle -> özellik -> eğit -> sürdür -> değerlendir."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ser.config import load_config
from ser.data.manifest import manifest_path, read_manifest
from tests.conftest import write_cfg


class Interrupted(Exception):
    pass


def args(**kw):
    return SimpleNamespace(device="cpu", overwrite=kw.get("overwrite", False))


def test_manifest_and_audit(prepared):
    from ser.data.audit import audit
    tmp, p = prepared
    cfg = load_config(p)
    df, meta = read_manifest(manifest_path(cfg))
    assert len(df) == 24 * 13
    assert (df.exclusion_reason.fillna("").str.startswith("label_not_in_main6:calm")).sum() == 24
    rep = audit(manifest_path(cfg), tmp / "reports")
    assert rep["passed"] and rep["laryngo_rows"] == 0
    assert set(df[df.split == "test"].speaker_id) == {f"ravdess:{a:02d}" for a in (1, 2, 3, 4)}


def test_manifest_not_overwritten_silently(prepared):
    from ser.data.prepare import prepare
    tmp, p = prepared
    with pytest.raises(FileExistsError):
        prepare(load_config(p), workers=0)


def test_manifest_tamper_detected(prepared, tmp_path):
    import shutil
    tmp, p = prepared
    src = manifest_path(load_config(p))
    dst = tmp_path / "manifest.csv"
    shutil.copy(src, dst)
    shutil.copy(src.with_suffix(".meta.json"), dst.with_suffix(".meta.json"))
    dst.write_text(dst.read_text().replace("ravdess:03-01-05", "ravdess:03-01-99", 1))
    with pytest.raises(ValueError):
        read_manifest(dst)


def test_frozen_training_standardization_uses_train_only(prepared):
    from ser.features import FeatureStore, aug_ids_of, store_key
    from ser.models import backbone_checksum
    from ser.schemes import select
    from ser.train import run_one
    tmp, p = prepared
    cfg = load_config(p)
    rd = run_one(cfg, 7, args())
    art = torch.load(rd / "checkpoints" / "best.pt", weights_only=False)
    df, meta = read_manifest(manifest_path(cfg))
    parts, _, _ = select(df, cfg)
    ids = sorted(set().union(*[set(x.sample_id) for x in parts.values()]))
    key, _ = store_key(cfg, meta, ids, backbone_checksum(cfg.path("backbone")), aug_ids_of(parts, cfg))
    st = FeatureStore.open(cfg.path("cache_root") / "features" / key, key)
    tr = st.index.sample_id.isin(set(parts["train"].sample_id)) & (st.index.variant == "clean")
    want = np.asarray(st.feats[np.where(tr)[0]], dtype=np.float64).mean(0)
    assert np.allclose(art["mu"], want, atol=1e-4)
    allm = np.asarray(st.feats[:], dtype=np.float64).mean(0)
    assert not np.allclose(art["mu"], allm, atol=1e-6)  # val/test dahil edilmedi
    st_json = json.loads((rd / "status.json").read_text())
    assert st_json["state"] == "finished"
    for f in ("config.yaml", "environment.json", "splits.csv", "history.jsonl", "model_card.md", "checksums.json"):
        assert (rd / f).exists(), f
    # bitmiş koşu tekrar çağrılınca atlanır, ezilmez
    mtime = (rd / "checkpoints" / "best.pt").stat().st_mtime
    run_one(cfg, 7, args())
    assert (rd / "checkpoints" / "best.pt").stat().st_mtime == mtime


def test_cache_key_mismatch_rejected(prepared):
    from ser.features import CacheMismatch, FeatureStore
    tmp, p = prepared
    root = next((load_config(p).path("cache_root") / "features").iterdir())
    with pytest.raises(CacheMismatch):
        FeatureStore.open(root, "0000000000000000")


def test_limit_in_main_config_rejected(prepared):
    from ser.features import extract
    tmp, p = prepared
    with pytest.raises(ValueError):
        extract(load_config(p, {"training": {"limit": 200}}))


def test_changed_config_refuses_resume(prepared):
    from ser.train import run_one
    tmp, p = prepared
    with pytest.raises(RuntimeError):
        run_one(load_config(p, {"training": {"hidden": 32}}), 7, args())


def _ft_cfg(prepared, name, **train):
    tmp, p = prepared
    from tests.conftest import ROOT  # noqa
    t = {"mode": "full_finetune", "max_epochs": 2, "patience": 5, "effective_batch_size": 8, "microbatch_size": 4,
         "epoch_size": 32, "checkpoint_every_steps": 0, "keep_last_checkpoint": True, "backbone_learning_rate": 1e-3, "head_learning_rate": 1e-2}
    t.update(train)
    return load_config(p, {"name": name, "backbone": {"frozen": False, "trainable_scope": "all"},
                           "features": {"mode": "on_the_fly_waveform", "pooled_cache_for_training": False},
                           "audio": {"max_window_seconds": 1.0, "window_hop_seconds": 0.5}, "training": t})


def test_full_finetune_updates_cnn_and_all_layers(prepared):
    from ser.models import SERModel, load_backbone, set_trainable
    cfg = _ft_cfg(prepared, "ftcheck")
    m = SERModel(load_backbone(cfg.path("backbone")), 6, hidden=8)
    rep = set_trainable(m, "all")
    assert rep["backbone_fully_trainable"]
    x = torch.randn(2, 16000)
    torch.nn.functional.cross_entropy(m(x), torch.tensor([0, 1])).backward()
    for name, p in m.named_parameters():
        if name in rep["unused_in_forward"]:
            assert not p.requires_grad
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    rep2 = set_trainable(m, "top:1")
    assert not rep2["backbone_fully_trainable"]
    assert rep2["groups"]["feature_extractor"]["trainable"] == 0 and rep2["groups"]["encoder.layer02"]["trainable"] > 0


def test_overfit_small_train_subset():
    """Küçük, etiketli bir eğitim alt kümesinde kayıp düşer (test verisi kullanılmaz)."""
    from ser.models import WLSHead
    torch.manual_seed(0)
    x = torch.randn(24, 3, 10)
    y = torch.arange(24) % 6
    x[torch.arange(24), :, y] += 3.0
    head = WLSHead(3, 10, 6, hidden=16)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    first = None
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(head(x), y)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def _weights(rd):
    ck = torch.load(rd / "checkpoints" / "last.pt", weights_only=False)
    return ck["model_trainable"], ck


def test_resume_after_interruption_matches_uninterrupted(prepared, monkeypatch):
    import ser.train as T
    from ser.train import run_one
    ref = run_one(_ft_cfg(prepared, "ref"), 7, args())
    w_ref, ck_ref = _weights(ref)
    orig = T.summarize
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Interrupted("simüle kesinti")
        return orig(*a, **k)

    cfg = _ft_cfg(prepared, "interrupted")
    monkeypatch.setattr(T, "summarize", boom)
    with pytest.raises(Interrupted):
        run_one(cfg, 7, args())
    monkeypatch.setattr(T, "summarize", orig)
    st = json.loads((T.run_dir_for(cfg, 7, "deploy") / "status.json").read_text())
    assert st["state"] == "failed"
    rd = run_one(cfg, 7, args())
    w, ck = _weights(rd)
    assert ck["global_step"] == ck_ref["global_step"]
    for k in w_ref:
        assert torch.allclose(w[k].float(), w_ref[k].float(), atol=1e-6), k


def test_mid_epoch_checkpoint_resume_completes(prepared, monkeypatch):
    import ser.train as T
    from ser.train import run_one
    cfg = _ft_cfg(prepared, "midepoch", max_epochs=1, checkpoint_every_steps=1)
    n = {"k": 0}
    orig = T.F.cross_entropy

    def ce(*a, **k):
        n["k"] += 1
        if n["k"] == 5:
            raise Interrupted
        return orig(*a, **k)

    monkeypatch.setattr(T.F, "cross_entropy", ce)
    with pytest.raises(Interrupted):
        run_one(cfg, 7, args())
    monkeypatch.setattr(T.F, "cross_entropy", orig)
    ck = torch.load(T.run_dir_for(cfg, 7, "deploy") / "checkpoints" / "last.pt", weights_only=False)
    assert ck["micro_in_epoch"] == 4 and not ck["epoch_done"]
    rd = run_one(cfg, 7, args())
    _, ck2 = _weights(rd)
    assert ck2["epoch_done"] and ck2["global_step"] == 4  # 32 örnek / (4 x 2)


def test_artifact_inference_matches_eval_path(prepared):
    """Kaydedilen model + Predictor, değerlendirme hattıyla aynı logitleri üretir."""
    from ser.evalcore import split_logits
    from ser.inference import Predictor
    from ser.train import run_dir_for
    tmp, p = prepared
    cfg = load_config(p)
    rd = run_dir_for(cfg, 7, "deploy")
    _, art, sub, logits, classes = split_logits(rd, "test", "cpu")
    pred = Predictor(rd, device=torch.device("cpu"))
    row = sub.iloc[0]
    from ser.audio import read_pcm
    r = pred.analyze(read_pcm(row.audio_path), sr=16000)
    assert r["status"] == "ok"
    from ser.metrics import softmax
    assert np.allclose(r["scores"], softmax(logits[0][None])[0], atol=2e-3)


def test_calibrate_and_evaluate_outputs(prepared):
    from ser.calibrate import calibrate
    from ser.evaluate import evaluate, negatives, synthetic_negatives
    from ser.inference import Predictor
    from ser.train import run_dir_for
    tmp, p = prepared
    rd = run_dir_for(load_config(p), 7, "deploy")
    cal = calibrate(rd, "cpu")
    assert cal["fitted_on"] == "calib" and cal["temperature"] > 0
    out = evaluate(rd, "test", "cpu", n_boot=20)
    assert set(out["by_language"]) == {"en"} and "selective" in out
    s = out["selective"]
    assert s["n_rejected"] + round(s["coverage"] * s["n_total"]) == s["n_total"]
    neg = negatives(Predictor(rd, device=torch.device("cpu")), synthetic_negatives()[:2])
    assert neg["false_accept"] == 0  # sessizlik / çok kısa için duygu üretilmez
