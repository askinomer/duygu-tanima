from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from ser.data.adapters.base import is_lfs_pointer
from ser.data.adapters.crema_d import CremaD
from ser.data.adapters.esd import ESDEnglish
from ser.data.adapters.iemocap import IEMOCAP
from ser.data.adapters.msp_podcast import MSPPodcast
from ser.data.adapters.ravdess import RAVDESSSpeech
from ser.labels import CLASSES, canonical

ROOT = Path(__file__).resolve().parents[1]


def test_class_order_fixed():
    assert CLASSES == ["neutral", "happy", "sad", "angry", "fearful", "disgust"]


@pytest.mark.parametrize("raw,want", [("happiness", "happy"), ("ANG", "angry"), ("anxiety", "fearful"),
                                      ("disgusted", "disgust"), ("nötr", "neutral")])
def test_canonical_maps(raw, want):
    assert canonical(raw) == (want, None)


@pytest.mark.parametrize("raw", ["calm", "boredom", "surprise", "contempt", "frustration", "other", "excited"])
def test_canonical_excludes_without_merging(raw):
    lab, reason = canonical(raw)
    assert lab is None and reason.startswith("label_not_in_main6")


def test_ravdess_parser_speech_only(fake_ravdess):
    rows = RAVDESSSpeech({"local_path": str(fake_ravdess)}, Path("/nonexistent")).discover()
    assert len(rows) == 24 * 13  # 12 konuşma + 1 calm; şarkı (03-02-...) alınmaz
    r = next(r for r in rows if r["sample_id"] == "ravdess:03-01-05-01-01-01-07")
    assert r["speaker_id"] == "ravdess:07" and r["original_label"] == "angry" and r["gender"] == "m"
    assert r["fold"] == "1"  # oyuncu 7 -> eski kat 1 (5-8)


def _lfs_pointer(p: Path):
    p.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n")


def test_crema_intended_vs_perceived_and_lfs(tmp_path):
    root = tmp_path / "CREMA-D"
    (root / "AudioWAV").mkdir(parents=True)
    (root / "processedResults").mkdir()
    sf.write(root / "AudioWAV" / "1001_DFA_ANG_XX.wav", np.zeros(1600, np.float32), 16000)
    sf.write(root / "AudioWAV" / "1002_IEO_HAP_HI.wav", np.zeros(1600, np.float32), 16000)
    _lfs_pointer(root / "AudioWAV" / "1003_TIE_SAD_XX.wav")
    pd.DataFrame({"FileName": ["1001_DFA_ANG_XX", "1002_IEO_HAP_HI", "1003_TIE_SAD_XX"],
                  "VoiceVote": ["A", "N", "S:N"]}).to_csv(root / "processedResults" / "summaryTable.csv")
    rows = CremaD({"local_path": str(root)}, tmp_path).discover()
    by = {r["source_recording_id"]: r for r in rows}
    assert by["1001_DFA_ANG_XX"]["intended_label"] == "angry" and by["1001_DFA_ANG_XX"]["perceived_label"] == "angry"
    assert by["1002_IEO_HAP_HI"]["intended_label"] == "happy" and by["1002_IEO_HAP_HI"]["perceived_label"] == "neutral"
    assert by["1003_TIE_SAD_XX"]["perceived_label"] == "tie:S:N"
    assert by["1003_TIE_SAD_XX"]["_pointer"] and is_lfs_pointer(root / "AudioWAV" / "1003_TIE_SAD_XX.wav")
    assert not is_lfs_pointer(root / "AudioWAV" / "1001_DFA_ANG_XX.wav")
    assert by["1002_IEO_HAP_HI"]["_label_for_canon"] == "happy"  # varsayılan politika: amaçlanan
    rows_p = CremaD({"local_path": str(root), "label_source": "perceived_voice"}, tmp_path).discover()
    byp = {r["source_recording_id"]: r for r in rows_p}
    assert byp["1002_IEO_HAP_HI"]["_label_for_canon"] == "neutral"
    assert byp["1003_TIE_SAD_XX"]["_label_for_canon"] is None  # eşitlik: etiket uydurulmaz


def test_msp_podcast_splits_and_unknown(tmp_path):
    root = tmp_path / "msp"
    (root / "Audios").mkdir(parents=True)
    (root / "Labels").mkdir()
    pd.DataFrame({"FileName": ["MSP-PODCAST_0001_0001.wav", "MSP-PODCAST_0002_0001.wav", "MSP-PODCAST_0003_0001.wav"],
                  "EmoClass": ["H", "C", "A"], "EmoAct": [4, 3, 5], "EmoVal": [5, 3, 2], "EmoDom": [4, 4, 5],
                  "SpkrID": [12, "Unknown", 7], "Gender": ["Female", "Male", "Male"],
                  "Split_Set": ["Train", "Development", "Test3"]}).to_csv(root / "Labels" / "labels_consensus.csv", index=False)
    (root / "Audios" / "x.wav").write_bytes(b"")
    rows = MSPPodcast({"local_path": str(root)}, tmp_path).discover()
    assert rows[0]["_label_for_canon"] == "happy" and rows[0]["speaker_id"] == "msp_podcast:12"
    assert rows[1]["_label_for_canon"] == "contempt" and rows[1]["speaker_id"] == "msp_podcast:unknown@0002"
    assert rows[2]["_excluded"] == "hidden_test3_labels"


def test_iemocap_four_class_policy(tmp_path):
    root = tmp_path / "IEMOCAP"
    ev = root / "Session1" / "dialog" / "EmoEvaluation"
    ev.mkdir(parents=True)
    ev.joinpath("Ses01F_impro01.txt").write_text(
        "[6.2901 - 8.2357]\tSes01F_impro01_F000\texc\t[2.5000, 2.5000, 2.5000]\n"
        "[10.0 - 11.0]\tSes01F_impro01_M001\tfru\t[2.0, 3.0, 3.0]\n")
    rows = IEMOCAP({"local_path": str(root)}, tmp_path).discover()
    assert rows[0]["_label_for_canon"] == "happy" and rows[0]["session_id"] == "iemocap:Session1"
    assert rows[1]["_label_for_canon"] is None  # fru -> angry yapılmaz
    assert all(r["_benchmark_only"] for r in rows)


def test_esd_drops_non_english_and_keeps_surprise_out(tmp_path):
    root = tmp_path / "ESD"
    for spk, emo in (("0011", "Angry"), ("0001", "Angry"), ("0012", "Surprise")):
        d = root / spk / emo
        d.mkdir(parents=True)
        sf.write(d / f"{spk}_000001.wav", np.zeros(1600, np.float32), 16000)
    rows = ESDEnglish({"local_path": str(root)}, tmp_path).discover()
    assert {r["speaker_id"] for r in rows} == {"esd_en:0011", "esd_en:0012"}
    assert canonical(next(r for r in rows if r["speaker_id"] == "esd_en:0012")["original_label"])[0] is None


AUDB = ROOT / "data_external" / "emodb" / "audb" / "emodb" / "2.0.0"


@pytest.mark.skipif(not AUDB.exists(), reason="EmoDB 2.0 yerelde yok (python -m ser.data download)")
def test_emodb2_real_metadata():
    from ser.data.adapters.emodb2 import EmoDB2
    rows = EmoDB2({}, ROOT / "data_external").discover()
    assert len(rows) == 816
    assert sum("laryngo" in str(r["source_path"]) for r in rows) == 0
    assert sum(r["subset"] == "gold535" for r in rows) == 535
    assert all(0 <= r["annotation_confidence"] <= 1 for r in rows)
    assert len({r["speaker_id"] for r in rows}) == 10
