"""Merkezi cihaz ve hassasiyet seçimi.

Hedef: eğitim fark edilmeden CPU'da çalışmasın. `require_accelerator: true` iken CUDA/MPS
bulunamazsa açık hata verilir. Seçilen cihaz her koşuda environment.json'a yazılır.
"""
from __future__ import annotations

import os

import torch


class AcceleratorRequired(RuntimeError):
    pass


def select_device(pref: str = "auto", require_accelerator: bool = False) -> torch.device:
    pref = (pref or "auto").lower()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if pref == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda", local_rank)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif pref == "cuda":
        if not torch.cuda.is_available():
            raise AcceleratorRequired("device=cuda istendi ama CUDA kullanılamıyor (sürücü/PyTorch CUDA wheel?).")
        dev = torch.device("cuda", local_rank)
    elif pref == "mps":
        if not torch.backends.mps.is_available():
            raise AcceleratorRequired("device=mps istendi ama MPS kullanılamıyor.")
        dev = torch.device("mps")
    elif pref == "cpu":
        dev = torch.device("cpu")
    else:
        raise ValueError(f"bilinmeyen cihaz: {pref}")
    if require_accelerator and dev.type == "cpu":
        raise AcceleratorRequired(
            "Bu config hızlandırıcı istiyor (backbone.require_accelerator: true) ama yalnız CPU bulundu. "
            "CUDA'lı PyTorch kurulumunu kontrol edin: python -m ser.doctor. Bilerek CPU'da denemek için "
            "--set backbone.require_accelerator=false kullanın.")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def select_precision(pref: str, device: torch.device) -> tuple[torch.dtype | None, bool, str]:
    """-> (autocast dtype ya da None, GradScaler gerekli mi, ad)."""
    pref = (pref or "auto").lower()
    if pref in ("fp32", "float32"):
        return None, False, "fp32"
    if device.type == "cuda":
        if pref in ("auto", "bf16") and torch.cuda.is_bf16_supported():
            return torch.bfloat16, False, "bf16"
        if pref == "bf16":
            raise RuntimeError("bf16 istendi ama bu GPU desteklemiyor.")
        return torch.float16, True, "fp16"
    if pref == "auto":
        return None, False, "fp32"  # CPU/MPS'te varsayılan float32 (sayısal güvenlik)
    if pref == "bf16":
        return torch.bfloat16, False, "bf16"
    if pref == "fp16":
        return torch.float16, False, "fp16"
    raise ValueError(f"bilinmeyen hassasiyet: {pref}")


def describe_device(device: torch.device) -> dict:
    d = {"type": device.type, "index": device.index, "torch": torch.__version__}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        d.update(name=p.name, vram_gb=round(p.total_memory / 2**30, 2), capability=f"{p.major}.{p.minor}",
                 cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                 bf16=torch.cuda.is_bf16_supported(), count=torch.cuda.device_count())
    elif device.type == "mps":
        d.update(name="Apple MPS")
    return d


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_memory_gb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
    if device.type == "mps":
        try:
            return round(torch.mps.driver_allocated_memory() / 2**30, 3)
        except Exception:  # noqa: BLE001
            return None
    return None
