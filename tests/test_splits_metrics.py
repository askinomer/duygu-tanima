import numpy as np
import pandas as pd
import pytest

from ser.data.splits import assign_deploy_splits, assign_duplicates, assign_groups, leakage_report
from ser.metrics import bootstrap_ci, compute, selection_score


def _df(rows):
    base = {"exclusion_reason": None, "provider_split": None, "session_id": None, "gender": "f",
            "canonical_pcm_sha256": None, "source_recording_id": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_duplicates_forced_into_same_group_and_split():
    rows = []
    for a in range(1, 25):
        for j in range(3):
            rows.append({"sample_id": f"ravdess:{a}-{j}", "corpus": "ravdess", "speaker_id": f"ravdess:{a:02d}",
                         "canonical_pcm_sha256": f"h{a}-{j}", "gender": "m" if a % 2 else "f",
                         "source_recording_id": f"{a}-{j}"})
    for c in range(1, 21):
        rows.append({"sample_id": f"crema_d:{c}", "corpus": "crema_d", "speaker_id": f"crema_d:{1000 + c}",
                     "canonical_pcm_sha256": f"c{c}", "gender": "m" if c % 2 else "f", "source_recording_id": str(c)})
    df = _df(rows)
    # crema_d:5'in bir kaydı ravdess:12 kaydının birebir kopyası (farklı korpus, aynı ses)
    df.loc[df.sample_id == "crema_d:5", "canonical_pcm_sha256"] = "h12-0"
    df = assign_groups(assign_duplicates(df))
    g = df.set_index("sample_id").group_id
    assert g["crema_d:5"] == g["ravdess:12-0"]
    df = assign_deploy_splits(df)
    sp = df.set_index("sample_id").split
    assert sp["crema_d:5"] == sp["ravdess:12-0"] == "train"  # kopya, sabit listedeki bölmeyi izler
    assert all(v["n_overlapping"] == 0 for k, v in leakage_report(df).items() if k != "speaker_id")


def test_conflicting_forced_groups_raise():
    rows = [{"sample_id": "ravdess:a", "corpus": "ravdess", "speaker_id": "ravdess:01", "canonical_pcm_sha256": "same"},
            {"sample_id": "ravdess:b", "corpus": "ravdess", "speaker_id": "ravdess:20", "canonical_pcm_sha256": "same"}]
    df = assign_groups(assign_duplicates(_df(rows)))
    with pytest.raises(ValueError):  # test oyuncusu ile train oyuncusu aynı kaydı paylaşıyor
        assign_deploy_splits(df)


def test_deploy_split_no_leakage():
    rows = [{"sample_id": f"crema_d:{c}-{j}", "corpus": "crema_d", "speaker_id": f"crema_d:{c}",
             "gender": "m" if c % 2 else "f", "canonical_pcm_sha256": f"{c}-{j}", "source_recording_id": f"{c}-{j}"}
            for c in range(91) for j in range(4)]
    df = assign_deploy_splits(assign_groups(assign_duplicates(_df(rows))))
    rep = leakage_report(df)
    assert all(v["n_overlapping"] == 0 for v in rep.values())
    spk = df.groupby("split").speaker_id.nunique()
    assert spk["test"] >= 12 and spk["val"] >= 8 and spk["calib"] >= 8 and spk["train"] >= 55


def test_msp_provider_splits_kept():
    rows = []
    for i, ps in enumerate(["Train"] * 6 + ["Development"] * 10 + ["Test1"] * 3 + ["Test2"] * 2):
        rows.append({"sample_id": f"msp_podcast:{i}", "corpus": "msp_podcast", "speaker_id": f"msp_podcast:{i % 7}",
                     "provider_split": ps, "canonical_pcm_sha256": str(i), "source_recording_id": str(i)})
    df = assign_deploy_splits(assign_groups(assign_duplicates(_df(rows))))
    assert (df[df.provider_split == "Train"].split == "train").all()
    assert set(df[df.provider_split == "Development"].split) <= {"val", "calib"}
    assert (df[df.provider_split.isin(["Test1", "Test2"])].split == "test").all()
    dev = df[df.provider_split == "Development"]
    assert dev.groupby("group_id").split.nunique().max() == 1
    rep = leakage_report(df)  # konuşmacılar resmi bölümler arasında paylaşılıyor: istisna olarak raporlanır
    assert rep["speaker_id"]["n_overlapping"] == 0 and rep["speaker_id"]["provider_protocol_exceptions"] > 0


def test_metrics_match_sklearn():
    from sklearn.metrics import balanced_accuracy_score, f1_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 6, 300), rng.integers(0, 6, 300)
    m = compute(y, p, list("abcdef"))
    assert m["uar"] == pytest.approx(balanced_accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert np.array(m["confusion"]).sum() == 300


def test_missing_class_is_reported_not_counted():
    y = np.array([0, 0, 1, 1])  # yalnız 2 sınıf destekli
    p = np.array([0, 1, 1, 1])
    m = compute(y, p, ["a", "b", "c"])
    assert m["missing_classes"] == ["c"] and m["uar"] == pytest.approx(0.75)
    assert m["per_class"]["c"]["recall"] is None and m["per_class"]["c"]["support"] == 0


def test_selection_score_weights_corpora_equally():
    df = pd.DataFrame({"corpus": ["big"] * 100 + ["small"] * 4, "y_true": [0, 1] * 50 + [0, 1, 0, 1],
                       "y_pred": [0, 1] * 50 + [1, 0, 1, 0]})
    s, per = selection_score(df, ["a", "b"])
    assert per == {"big": 1.0, "small": 0.0} and s == 0.5


def test_bootstrap_resamples_groups():
    df = pd.DataFrame({"speaker_id": np.repeat(list("abcdef"), 10), "y_true": np.tile([0, 1], 30),
                       "y_pred": np.tile([0, 1], 30)})
    ci = bootstrap_ci(df, ["x", "y"], "speaker_id", n_boot=50)
    assert ci["n_groups"] == 6 and ci["low"] == ci["high"] == 1.0


def test_duplicate_label_conflicts_excluded():
    from ser.data.prepare import resolve_duplicate_labels
    df = _df([
        {"sample_id": "crema_d:a_HAP", "corpus": "crema_d", "speaker_id": "crema_d:1006", "canonical_pcm_sha256": "x", "canonical_label": "happy"},
        {"sample_id": "crema_d:a_NEU", "corpus": "crema_d", "speaker_id": "crema_d:1006", "canonical_pcm_sha256": "x", "canonical_label": "neutral"},
        {"sample_id": "ravdess:r1", "corpus": "ravdess", "speaker_id": "ravdess:07", "canonical_pcm_sha256": "y", "canonical_label": "happy"},
        {"sample_id": "ravdess:r2", "corpus": "ravdess", "speaker_id": "ravdess:07", "canonical_pcm_sha256": "y", "canonical_label": "happy"},
    ])
    out = resolve_duplicate_labels(assign_duplicates(df)).set_index("sample_id").exclusion_reason
    assert out["crema_d:a_HAP"].startswith("duplicate_label_conflict") and out["crema_d:a_NEU"].startswith("duplicate_label_conflict")
    assert pd.isna(out["ravdess:r1"]) and out["ravdess:r2"] == "duplicate_of:ravdess:r1"
