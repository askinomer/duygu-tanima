"""EmoDB 2.0 (audb, sürüm sabit). Yalnız `wav/` konuşma dosyaları; `laryngo/` YÜKLENMEZ.

535 kayıtlık eski gold alt küme = emotion.categories.{train,test}.gold_standard tabloları;
kalan 281 kayıt 'ambiguous'. Confidence/naturalness alanları korunur. 535 ve 816 iki bağımsız
korpus gibi birleştirilmez: tek korpus, `subset` alanı gold/ambiguous.
"""
from __future__ import annotations

from pathlib import Path

from .base import Adapter

LEGACY_FOLDS = {"03": 0, "08": 0, "10": 1, "09": 1, "11": 2, "13": 2, "12": 3, "14": 3, "15": 4, "16": 4}
MEDIA = r"^wav/.*\.wav$"


class EmoDB2(Adapter):
    key = "emodb"
    corpus = "emodb"
    language = "de"
    license_id = "CC0-1.0"
    version = "2.0.0"
    open_download = True

    def cache_root(self) -> Path:
        return self.root() / "audb"

    def _load(self, only_metadata: bool):
        import audb
        tables = ["files", "emotion", "emotion.categories.train.gold_standard",
                  "emotion.categories.test.gold_standard", "emotion.categories.ambiguous"]
        return audb.load("emodb", version=self.version, tables=tables, media=MEDIA, attachments=[],
                         only_metadata=only_metadata, full_path=False, cache_root=str(self.cache_root()),
                         num_workers=4, verbose=False)

    def find_root(self):
        c = self.cache_root() / "emodb" / self.version
        return c if c.exists() and any(c.rglob("wav/*.wav")) else None

    def download(self) -> None:
        db = self._load(only_metadata=True)
        files = db["files"].get()
        assert not any(str(f).startswith("laryngo/") for f in files.index), "laryngo tablosu seçildi"
        print(f"  EmoDB {self.version} metadata: {len(files)} konuşma dosyası")
        db = self._load(only_metadata=False)
        print(f"  ses: {db.root}")

    def discover(self) -> list[dict]:
        db = self._load(only_metadata=False)
        root = Path(db.root)
        files = db["files"].get()
        emo = db["emotion"].get()
        gold = set(db["emotion.categories.train.gold_standard"].get().index) | \
            set(db["emotion.categories.test.gold_standard"].get().index)
        amb = set(db["emotion.categories.ambiguous"].get().index)
        spk = db.misc_tables["speaker"].get() if "speaker" in db.misc_tables else None
        rows = []
        for f in files.index:
            if not str(f).startswith("wav/"):
                continue  # laryngo/ asla
            s = int(files.loc[f, "speaker"])
            sid = f"{s:02d}"
            g = None
            if spk is not None and s in spk.index:
                g = {"male": "m", "female": "f"}.get(str(spk.loc[s, "gender"]))
            e = emo.loc[f]
            subset = "gold535" if f in gold else ("ambiguous281" if f in amb else "unlisted")
            rows.append(self.base_row(
                source_path=root / f, sample_id=f"emodb:{Path(f).stem}", speaker_id=f"emodb:{sid}",
                source_recording_id=Path(f).stem, original_label=str(e["emotion"]),
                intended_label=str(e["emotion"]), annotation_confidence=float(e["emotion.confidence"]),
                naturalness=float(e["emotion.naturalness"]), gender=g, subset=subset,
                fold=str(LEGACY_FOLDS[sid]), label_source="audb:emotion(gold rater)"))
        return rows
