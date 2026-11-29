"""Korpus adaptörleri. Her adaptör ham dosyaları bulur ve ortak satır alanlarını üretir."""
from .base import AccessRequired, Adapter  # noqa: F401
from .crema_d import CremaD
from .emodb2 import EmoDB2
from .esd import ESDEnglish
from .iemocap import IEMOCAP
from .msp_podcast import MSPPodcast
from .ravdess import RAVDESSSpeech

REGISTRY = {a.key: a for a in (RAVDESSSpeech, CremaD, EmoDB2, MSPPodcast, IEMOCAP, ESDEnglish)}


def get_adapter(key: str, entry: dict, data_root):
    if key not in REGISTRY:
        raise KeyError(f"'{key}' için importer yok. data_sources.yaml'daki durumuna bakın.")
    return REGISTRY[key](entry or {}, data_root)
