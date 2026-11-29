"""RAVDESS, yalnız konuşma alt kümesi (Audio_Speech_Actors_01-24.zip)."""
from __future__ import annotations

import re

from .base import Adapter, download_file, safe_extract

RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.wav$")
EMO = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
       "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
MD5 = "bc696df654c87fed845eb13823edef8a"
# eski benchmark katları: 6 kat x 4 oyuncu (2E+2K)
LEGACY_FOLDS = {4 * k + i: k for k in range(6) for i in range(1, 5)}


class RAVDESSSpeech(Adapter):
    key = "ravdess_speech"
    corpus = "ravdess"
    language = "en"
    license_id = "CC-BY-NC-SA-4.0"
    version = "1.0.0-zenodo1188976"
    open_download = True

    def download(self) -> None:
        root = self.root()
        if self.find_root():
            print(f"RAVDESS zaten var: {self.find_root()}")
            return
        z = download_file(self.entry.get("url", URL), root / "_download" / "Audio_Speech_Actors_01-24.zip",
                          md5=self.entry.get("md5", MD5))
        n = safe_extract(z, root, lambda name: name.lower().endswith(".wav"))
        print(f"  {n} wav açıldı -> {root}")

    def discover(self) -> list[dict]:
        root = self.find_root()
        rows = []
        for p in sorted(root.rglob("*.wav")):
            m = RE.match(p.name)
            if not m:
                continue
            modality, vocal, emo, inten, stmt, rep, actor = m.groups()
            if modality != "03" or vocal != "01":  # yalnız ses, yalnız konuşma
                continue
            a = int(actor)
            label = EMO[emo]
            rows.append(self.base_row(
                source_path=p, sample_id=f"ravdess:{p.stem}", speaker_id=f"ravdess:{a:02d}",
                source_recording_id=p.stem, original_label=label, intended_label=label,
                gender="m" if a % 2 else "f", fold=str(LEGACY_FOLDS[a]),
                subset=f"intensity={'normal' if inten == '01' else 'strong'};statement={stmt};rep={rep}",
                label_source="intended(filename)"))
        return rows
