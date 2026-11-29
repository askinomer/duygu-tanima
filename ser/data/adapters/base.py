from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from ...config import resolve_path


class AccessRequired(RuntimeError):
    """Kaynak imzalı anlaşma/kayıt gerektiriyor; kullanıcı adına imza/e-posta yapılmaz."""


class Adapter:
    key = "base"
    corpus = "base"
    language = "en"
    license_id = "unknown"
    version = "unknown"
    open_download = False  # resmi, anonim indirme bağlantısı var mı

    def __init__(self, entry: dict, data_root: Path):
        self.entry = entry or {}
        self.data_root = Path(data_root)
        self.version = str(self.entry.get("version", self.version))

    # -- yollar ------------------------------------------------------------------
    def root(self) -> Path:
        lp = self.entry.get("local_path")
        if lp:
            return resolve_path(lp)
        return self.data_root / self.corpus

    def candidates(self) -> list[Path]:
        out = [self.root()]
        for extra in self.entry.get("fallback_paths", []) or []:
            out.append(resolve_path(extra))
        return out

    def find_root(self) -> Path | None:
        for c in self.candidates():
            if c.exists() and any(c.rglob("*.wav")):
                return c
        return None

    # -- erişim ------------------------------------------------------------------
    def status(self) -> tuple[str, str]:
        r = self.find_root()
        if r is not None:
            return "available", str(r)
        if self.open_download:
            return "not_downloaded", "python -m ser.data download ile indirilebilir"
        return "awaiting_access", self.entry.get("access_note", "erişim onayı ve yerel arşiv gerekli")

    def download(self) -> None:
        raise AccessRequired(f"{self.key}: {self.entry.get('access_note', 'resmi erişim gerekli')}")

    def discover(self) -> list[dict]:
        raise NotImplementedError

    def base_row(self, **kw) -> dict:
        row = {"corpus": self.corpus, "corpus_version": self.version, "language": self.language,
               "license_id": self.license_id, "channel": None, "start_s": None, "end_s": None,
               "session_id": None, "annotation_confidence": None, "naturalness": None,
               "intended_label": None, "perceived_label": None, "provider_split": None,
               "subset": None, "gender": None, "fold": None}
        row.update(kw)
        return row


# -- güvenli indirme/açma yardımcıları ------------------------------------------------
def download_file(url: str, dest: Path, md5: str | None = None, sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and _check(dest, md5, sha256):
        print(f"  zaten var ve özet doğru: {dest}")
        return dest
    tmp = dest.with_name(dest.name + ".part")
    print(f"  indiriliyor: {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:  # noqa: S310 (resmi URL, config'ten)
        shutil.copyfileobj(r, f, length=1 << 20)
    if not _check(tmp, md5, sha256):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"özet uyuşmadı: {url}")
    tmp.replace(dest)
    return dest


def _check(path: Path, md5: str | None, sha256: str | None) -> bool:
    if md5:
        h = hashlib.md5()  # noqa: S324 sağlayıcı MD5 yayımlıyor
    elif sha256:
        h = hashlib.sha256()
    else:
        return path.exists()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == (md5 or sha256)


def safe_extract(zip_path: Path, out_dir: Path, member_filter=None) -> int:
    """Zip-slip korumalı açma; yalnız filtreye uyan üyeler."""
    out_dir = out_dir.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir() or (member_filter and not member_filter(m.filename)):
                continue
            target = (out_dir / m.filename).resolve()
            if out_dir not in target.parents:
                raise RuntimeError(f"güvensiz zip üyesi: {m.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def is_lfs_pointer(path: Path) -> bool:
    try:
        if path.stat().st_size > 1024:
            return False
        with open(path, "rb") as f:
            return f.read(len(LFS_HEADER)) == LFS_HEADER
    except OSError:
        return False
