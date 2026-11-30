"""CREMA-D (yalnız AudioWAV + metadata). Dosya adındaki amaçlanan duygu ile dinleyicilerin
yalnız sesten algıladığı etiket (summaryTable.csv VoiceVote) ayrı alanlarda tutulur.

İndirme (üçüncü taraf veri klasöründe, proje klonunun içinde değil):
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/CheyneyComputerScience/CREMA-D.git CREMA-D
    git -C CREMA-D lfs pull --include="AudioWAV/*.wav" --exclude=""
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter

import pandas as pd

from .base import Adapter, is_lfs_pointer

RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})\.wav$")
CODE = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
VOTE = {"A": "angry", "D": "disgust", "F": "fearful", "H": "happy", "N": "neutral", "S": "sad"}
REPO = "https://github.com/CheyneyComputerScience/CREMA-D.git"


class CremaD(Adapter):
    key = "crema_d"
    corpus = "crema_d"
    language = "en"
    license_id = "ODbL-1.0(database)+DbCL-1.0(contents)"
    version = "git-main"
    open_download = True

    def find_root(self):
        for c in self.candidates():
            if (c / "AudioWAV").exists():
                return c
        return None

    def download(self) -> None:
        root = self.root()
        if shutil.which("git") is None or subprocess.run(["git", "lfs", "version"], capture_output=True).returncode:
            raise RuntimeError("CREMA-D için git ve git-lfs gerekli (https://git-lfs.com). Kurup tekrar deneyin.")
        env = dict(os.environ)
        prev = env.get("GIT_LFS_SKIP_SMUDGE")
        if not (root / ".git").exists():
            root.parent.mkdir(parents=True, exist_ok=True)
            env["GIT_LFS_SKIP_SMUDGE"] = "1"
            subprocess.run(["git", "clone", REPO, str(root)], check=True, env=env)
        if prev is None:
            env.pop("GIT_LFS_SKIP_SMUDGE", None)
        else:
            env["GIT_LFS_SKIP_SMUDGE"] = prev
        # LFS yalnız bu klon için etkinleştirilir (kullanıcının global git ayarı değişmez)
        subprocess.run(["git", "-C", str(root), "lfs", "install", "--local"], check=True, env=env)
        subprocess.run(["git", "-C", str(root), "lfs", "pull", "--include=AudioWAV/*.wav", "--exclude="],
                       check=True, env=env)
        n_ptr = sum(is_lfs_pointer(p) for p in (root / "AudioWAV").glob("*.wav"))
        if n_ptr:
            raise RuntimeError(f"{n_ptr} WAV hâlâ LFS işaretçisi. GitHub LFS kotası dolmuş olabilir; "
                               "resmi README'deki GitLab aynasını kontrol edin.")
        self.commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()

    def voice_votes(self, root) -> dict:
        """summaryTable.csv -> {clip: VoiceVote}. Yoksa boş."""
        p = root / "processedResults" / "summaryTable.csv"
        if not p.exists():
            return {}
        df = pd.read_csv(p)
        col = {c.lower(): c for c in df.columns}
        if "filename" not in col or "voicevote" not in col:
            return {}
        return dict(zip(df[col["filename"]].astype(str), df[col["voicevote"]].astype(str)))

    def discover(self) -> list[dict]:
        root = self.find_root()
        votes = self.voice_votes(root)
        rows = []
        for p in sorted((root / "AudioWAV").glob("*.wav")):
            m = RE.match(p.name)
            if not m:
                continue
            actor, sentence, emo, level = m.groups()
            intended = CODE.get(emo)
            vote = votes.get(p.stem)
            perceived = None
            if vote and vote != "nan":
                parts = vote.split(":")
                perceived = VOTE.get(parts[0]) if len(parts) == 1 else f"tie:{vote}"
            policy = self.entry.get("label_source", "intended")
            if policy == "perceived_voice":
                label = perceived if perceived and not perceived.startswith("tie") else None
                src = "perceived(VoiceVote)"
            else:
                label, src = intended, "intended(filename)"
            rows.append(self.base_row(
                source_path=p, sample_id=f"crema_d:{p.stem}", speaker_id=f"crema_d:{actor}",
                source_recording_id=p.stem, original_label=emo, intended_label=intended,
                perceived_label=perceived, subset=f"sentence={sentence};level={level}",
                label_source=src, _label_for_canon=label,
                _pointer=is_lfs_pointer(p)))
        return rows

    @staticmethod
    def disagreement(rows) -> dict:
        c = Counter()
        for r in rows:
            if r.get("perceived_label") is None:
                c["no_vote"] += 1
            elif str(r["perceived_label"]).startswith("tie"):
                c["tie"] += 1
            elif r["perceived_label"] == r["intended_label"]:
                c["agree"] += 1
            else:
                c["disagree"] += 1
        return dict(c)
