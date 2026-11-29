"""IEMOCAP importer (araştırma erişim anlaşması gerekli; indirme yapmaz).

Ayrı, oturum tabanlı DÖRT sınıflı benchmark için kullanılır (exc -> happy birleşimi açıkça
kaydedilir, fru -> angry YAPILMAZ). Ana altı sınıflı eğitim için kullanılmaz.
Beklenen yapı: <root>/Session{1..5}/dialog/EmoEvaluation/*.txt ve
<root>/Session{n}/sentences/wav/<dialog>/<turn>.wav
"""
from __future__ import annotations

import re

from ...labels import IEMOCAP4_MAP, IEMOCAP4_POLICY
from .base import Adapter

LINE = re.compile(r"^\[(\d+\.\d+) - (\d+\.\d+)\]\t(\S+)\t(\w+)\t\[(.+)\]")


class IEMOCAP(Adapter):
    key = "iemocap"
    corpus = "iemocap"
    language = "en"
    license_id = "IEMOCAP research release agreement"
    version = "full_release"

    def find_root(self):
        for c in self.candidates():
            if (c / "Session1").exists():
                return c
        return None

    def discover(self) -> list[dict]:
        root = self.find_root()
        rows = []
        for sess in range(1, 6):
            for txt in sorted((root / f"Session{sess}" / "dialog" / "EmoEvaluation").glob("*.txt")):
                for line in txt.read_text(errors="replace").splitlines():
                    m = LINE.match(line)
                    if not m:
                        continue
                    s, e, turn, emo, vad = m.groups()
                    dialog = turn.rsplit("_", 1)[0]
                    wav = root / f"Session{sess}" / "sentences" / "wav" / dialog / f"{turn}.wav"
                    sex = turn.rsplit("_", 1)[1][0]
                    rows.append(self.base_row(
                        source_path=wav, sample_id=f"iemocap:{turn}",
                        speaker_id=f"iemocap:Ses{sess:02d}{sex}", session_id=f"iemocap:Session{sess}",
                        source_recording_id=dialog, original_label=emo, perceived_label=emo,
                        start_s=float(s), end_s=float(e), gender=sex.lower(), fold=str(sess),
                        subset=f"vad=[{vad}];{'impro' if 'impro' in dialog else 'script'}",
                        label_source=IEMOCAP4_POLICY, _label_for_canon=IEMOCAP4_MAP.get(emo),
                        _benchmark_only=True))
        return rows
