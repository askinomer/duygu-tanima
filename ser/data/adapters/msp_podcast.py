"""MSP-Podcast importer (erişim onayı ve yerel arşiv gerektirir; indirme yapmaz).

Beklenen yerel yapı (sağlayıcı arşivi açıldıktan sonra):
    <root>/Audios/*.wav
    <root>/Labels/labels_consensus.csv   (FileName, EmoClass, EmoAct, EmoVal, EmoDom, SpkrID, Gender, Split_Set)
Sütun adları büyük/küçük harf duyarsız eşlenir; 2.0 sürümünde farklı bir ad bulunursa açık
hata verilir ve bulunan sütunlar listelenir (sessiz tahmin yapılmaz).
Resmi bölümler korunur: Train -> train, Development -> val/calib (grup bazlı), Test1/Test2 -> test,
Test3 etiketleri gizli olduğundan dışlanır.
"""
from __future__ import annotations

import pandas as pd

from .base import Adapter

CODE = {"N": "neutral", "H": "happy", "S": "sad", "A": "angry", "F": "fear", "D": "disgust",
        "U": "surprise", "C": "contempt", "O": "other", "X": "no_agreement"}
NEED = {"filename": None, "emoclass": None, "spkrid": None, "split_set": None}


class MSPPodcast(Adapter):
    key = "msp_podcast"
    corpus = "msp_podcast"
    language = "en"
    license_id = "MSP-Podcast academic license (institutional agreement)"
    version = "2.0"

    def find_root(self):
        for c in self.candidates():
            if (c / "Labels").exists() and (c / "Audios").exists():
                return c
        return None

    def labels_file(self, root):
        for name in ("labels_consensus.csv", "labels_consensus_2.0.csv"):
            p = root / "Labels" / name
            if p.exists():
                return p
        cands = sorted((root / "Labels").glob("*consensus*.csv"))
        if not cands:
            raise FileNotFoundError(f"{root/'Labels'} altında consensus etiket dosyası yok")
        return cands[0]

    def discover(self) -> list[dict]:
        root = self.find_root()
        df = pd.read_csv(self.labels_file(root))
        col = {c.lower(): c for c in df.columns}
        miss = [k for k in NEED if k not in col]
        if miss:
            raise ValueError(f"MSP-Podcast etiket dosyasında beklenen sütunlar yok: {miss}; bulunan: {list(df.columns)}")
        rows = []
        for _, r in df.iterrows():
            fn = str(r[col["filename"]])
            split = str(r[col["split_set"]])
            code = str(r[col["emoclass"]]).strip()
            spk = str(r[col["spkrid"]]).strip()
            podcast = fn.split("_")[1] if fn.count("_") >= 2 else "unknown"
            known = spk.lower() not in ("unknown", "nan", "")
            extra = {k: r[col[k]] for k in ("emoact", "emoval", "emodom") if k in col}
            rows.append(self.base_row(
                source_path=root / "Audios" / fn, sample_id=f"msp_podcast:{fn.rsplit('.', 1)[0]}",
                speaker_id=f"msp_podcast:{spk}" if known else f"msp_podcast:unknown@{podcast}",
                session_id=f"msp_podcast:podcast{podcast}", source_recording_id=fn.rsplit(".", 1)[0],
                original_label=code, perceived_label=CODE.get(code, code), provider_split=split,
                gender={"male": "m", "female": "f"}.get(str(r.get(col.get("gender", ""), "")).lower()),
                subset=";".join(f"{k}={v}" for k, v in extra.items()),
                label_source="perceived(consensus primary)", _label_for_canon=CODE.get(code, code),
                _excluded="hidden_test3_labels" if split.lower() == "test3" else None))
        return rows
