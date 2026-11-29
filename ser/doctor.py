"""Ortam ve donanım keşfi; kilit dosyası; gerçek cihazda kısa forward/backward testi.

    python -m ser.doctor --config configs/v2/natural_en_de.yaml
    python -m ser.doctor --config ... --freeze        # env/lock-<os>-<host>.txt + env/doctor-<host>.json
    python -m ser.doctor --config ... --gpu-test      # gerçek gövdeyle forward/backward/mixed precision
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import load_config, parse_overrides, project_root


def ram_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return round(int(out) / 2**30, 1)
        except Exception:  # noqa: BLE001
            return None


def report(cfg) -> dict:
    r: dict = {"os": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
               "executable": sys.executable, "venv": sys.prefix != sys.base_prefix, "cpu_count": os.cpu_count(),
               "ram_gb": ram_gb(), "project_root": str(project_root())}
    try:
        import torch
        r["torch"] = torch.__version__
        r["cuda_available"] = torch.cuda.is_available()
        r["cuda_version"] = torch.version.cuda
        r["gpus"] = [{"name": torch.cuda.get_device_properties(i).name,
                      "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
                      "capability": "%d.%d" % torch.cuda.get_device_capability(i)}
                     for i in range(torch.cuda.device_count())]
        r["bf16"] = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        r["mps_available"] = torch.backends.mps.is_available()
        try:
            r["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                              "--format=csv,noheader"], capture_output=True, text=True,
                                             timeout=10).stdout.strip() or None
        except (FileNotFoundError, subprocess.TimeoutExpired):
            r["nvidia_smi"] = None
    except ImportError:
        r["torch"] = None
    import importlib.metadata as md
    pk = {}
    for name in ("torchaudio", "transformers", "librosa", "soundfile", "numpy", "scipy", "pandas", "scikit-learn",
                 "PyYAML", "pytest", "audb", "silero-vad", "matplotlib"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    r["packages"] = pk
    disks = {}
    for key in ("data_root", "cache_root", "runs_root"):
        p = cfg.path(key)
        q = p
        while not q.exists():
            q = q.parent
        u = shutil.disk_usage(q)
        disks[key] = {"path": str(p), "free_gb": round(u.free / 2**30, 1), "total_gb": round(u.total / 2**30, 1)}
    r["disks"] = disks
    r["git_lfs"] = shutil.which("git-lfs") is not None
    bb = cfg.path("backbone")
    r["backbone"] = {"path": str(bb), "exists": (bb / "config.json").exists()}
    if r["backbone"]["exists"]:
        from .models import backbone_checksum
        try:
            r["backbone"].update(backbone_checksum(bb))
            conv = r["backbone"].get("conversion") or {}
            r["backbone"]["source_verified"] = conv.get("source_sha256") == cfg["backbone"]["expected_source_sha256"]
        except Exception as e:  # noqa: BLE001
            r["backbone"]["error"] = str(e)
    pc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    r["pip_check"] = (pc.stdout or pc.stderr).strip()
    try:
        from .audio import AudioProcessor
        r["preprocessing"] = AudioProcessor.from_config(cfg).signature()
    except Exception as e:  # noqa: BLE001
        r["preprocessing_error"] = str(e)
    return r


def gpu_test(cfg) -> dict:
    """Gerçek gövdeyle: forward, backward, seçilen hassasiyet; kısa süre ölçümü."""
    import torch

    from .device import select_device, select_precision
    from .models import SERModel, load_backbone, set_trainable
    dev = select_device(cfg["backbone"]["device"], cfg["backbone"]["require_accelerator"])
    ac, scaler_needed, name = select_precision(cfg["training"]["precision"], dev)
    model = SERModel(load_backbone(cfg.path("backbone")), 6)
    set_trainable(model, "all")
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev).train()
    x = torch.randn(2, int(16000 * cfg["audio"]["max_window_seconds"]), device=dev)
    y = torch.tensor([0, 1], device=dev)
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_needed)
    t0 = time.time()
    with torch.autocast(dev.type, dtype=ac, enabled=ac is not None):
        loss = torch.nn.functional.cross_entropy(model(x).float(), y)
    scaler.scale(loss).backward()
    g = [p.grad for p in model.backbone.feature_extractor.parameters() if p.grad is not None]
    ok = torch.isfinite(loss).item() and len(g) > 0 and all(torch.isfinite(t).all() for t in g)
    return {"device": str(dev), "precision": name, "loss": float(loss), "cnn_grads": len(g), "finite": bool(ok),
            "seconds": round(time.time() - t0, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser.doctor")
    ap.add_argument("--config", required=True)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--gpu-test", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, parse_overrides(a.set))
    r = report(cfg)
    if a.gpu_test:
        r["gpu_test"] = gpu_test(cfg)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    problems = []
    if not r.get("venv"):
        problems.append("Sanal ortam (.venv) içinde değilsiniz.")
    if cfg["backbone"]["require_accelerator"] and not (r.get("cuda_available") or r.get("mps_available")):
        problems.append("Hızlandırıcı yok ama config require_accelerator: true.")
    if not r["backbone"]["exists"]:
        problems.append("Gövde yok: python src/convert_wavlm.py --download")
    elif r["backbone"].get("source_verified") is False:
        problems.append("Gövde kaynak özeti doğrulanamadı (conversion.json yok ya da farklı). Dönüştürücüyü yeniden çalıştırın.")
    if r["packages"].get("silero-vad") is None:
        problems.append("silero-vad kurulu değil; enerji tabanlı yedek VAD kullanılır (ön işleme imzası değişir).")
    if "No broken requirements" not in r.get("pip_check", "No broken requirements"):
        problems.append("pip check sorun bildirdi.")
    if a.freeze:
        host = platform.node().split(".")[0] or "host"
        env_dir = project_root() / "env"
        env_dir.mkdir(exist_ok=True)
        frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
        tag = f"{platform.system().lower()}-{platform.machine()}-{host}"
        (env_dir / f"lock-{tag}.txt").write_text(
            f"# {r['os']} | python {r['python']} | torch {r.get('torch')} cuda {r.get('cuda_version')} | "
            f"gpus {[g['name'] for g in r.get('gpus', [])]} | nvidia {r.get('nvidia_smi')}\n" + frz)
        (env_dir / f"doctor-{tag}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
        print(f"Kilit dosyası: {env_dir / f'lock-{tag}.txt'}")
    print("\nSORUNLAR:\n  " + "\n  ".join(problems) if problems else "\nSorun bulunmadı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
