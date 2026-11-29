"""ESD İngilizce alt kümesi (konuşmacı 0011-0020). Lisans formu gerekir; indirme yapmaz.

Yalnız ana altı sınıfa uyan dört sınıf (nötr, mutlu, öfkeli, üzgün) aktarılır; 'Surprise'
başka sınıfa çevrilmez, dışlanır. Korku/tiksinme sağlamadığı raporlanır.
"""
from __future__ import annotations

from .base import Adapter

EMO = {"neutral": "neutral", "happy": "happy", "angry": "angry", "sad": "sad", "surprise": "surprise"}


class ESDEnglish(Adapter):
    key = "esd_en"
    corpus = "esd_en"
    language = "en"
    license_id = "ESD research license form"
    version = "v1"

    def discover(self) -> list[dict]:
        root = self.find_root()
        rows = []
        for p in sorted(root.rglob("*.wav")):
            parts = p.relative_to(root).parts
            spk = next((x for x in parts if x.isdigit() and len(x) == 4), None)
            emo = next((x.lower() for x in parts if x.lower() in EMO), None)
            if spk is None or emo is None or not (11 <= int(spk) <= 20):
                continue
            sub = next((x for x in parts if x in ("train", "evaluation", "test")), None)
            rows.append(self.base_row(
                source_path=p, sample_id=f"esd_en:{p.stem}", speaker_id=f"esd_en:{spk}",
                source_recording_id=p.stem, original_label=emo, intended_label=emo,
                provider_split=sub, label_source="intended(folder)"))
        return rows
