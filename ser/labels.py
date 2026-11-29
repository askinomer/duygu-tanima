"""Sabit etiket sözlüğü ve sürümlü etiket politikası.

Ana sınıf sırası değişmez: neutral, happy, sad, angry, fearful, disgust.
Ana altı sınıf dışında kalan etiketler (calm, boredom, surprise, contempt, other,
frustration, stil etiketleri...) başka sınıfa birleştirilmez; `exclusion_reason` ile dışlanır.
"""
from __future__ import annotations

CLASSES = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
LABEL_POLICY_VERSION = "lp-v2.0"

TR_NAMES = {
    "neutral": "Nötr", "happy": "Mutlu", "sad": "Üzgün", "angry": "Öfkeli",
    "fearful": "Korkmuş", "disgust": "Tiksinmiş",
}

# küçük harfe çevrilmiş ham etiket -> ana etiket
_CANON = {
    "neutral": "neutral", "neu": "neutral", "nötr": "neutral",
    "happiness": "happy", "happy": "happy", "joy": "happy", "hap": "happy",
    "sadness": "sad", "sad": "sad",
    "anger": "angry", "angry": "angry", "ang": "angry",
    "fear": "fearful", "fearful": "fearful", "anxiety": "fearful", "fea": "fearful",
    "disgust": "disgust", "disgusted": "disgust", "dis": "disgust",
}
_EXCLUDED = {
    "calm", "boredom", "surprise", "surprised", "sur", "contempt", "other", "oth",
    "frustration", "frustrated", "fru", "excited", "excitement", "exc", "xxx", "no_agreement",
}


def canonical(label: str | None) -> tuple[str | None, str | None]:
    """Ham etiket -> (ana etiket, dışlama nedeni). İkisinden biri None'dır."""
    if label is None:
        return None, "missing_label"
    key = str(label).strip().lower()
    if key in _CANON:
        return _CANON[key], None
    if key in _EXCLUDED:
        return None, f"label_not_in_main6:{key}"
    return None, f"unknown_label:{key}"


# IEMOCAP için ayrı, açıkça tanımlı dört sınıflı benchmark politikası
IEMOCAP4_CLASSES = ["neutral", "happy", "sad", "angry"]
IEMOCAP4_POLICY = "iemocap4-v1: neu->neutral, hap+exc->happy, sad->sad, ang->angry; diğerleri dışlanır (fru->angry YAPILMAZ)"
IEMOCAP4_MAP = {"neu": "neutral", "hap": "happy", "exc": "happy", "sad": "sad", "ang": "angry"}

# Eski benchmark (A) için RAVDESS sekiz sınıf sırası
RAVDESS8_CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
