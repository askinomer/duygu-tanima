"""Modeller.

- WLSHead: 25 katmanın (CNN sonrası + 24 transformer) öğrenilebilir ağırlıklı toplamı + MLP.
  Eski hattaki mimarinin aynısı (256 gizli birim, dropout 0,2/0,3).
- SERModel: dalga formu -> WavLM -> her katmanda maskeli ortalama/std havuzlama -> normalizasyon
  -> WLSHead. Dondurulmuş, kısmi ve tam fine-tune bu sınıfla yapılır; dondurulmuş modelde
  normalizasyon eğitim kümesinden hesaplanan z-skor (mu/sd), fine-tune'da parametresiz LayerNorm.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn as nn


class WLSHead(nn.Module):
    def __init__(self, n_layers: int, dim: int, n_cls: int, hidden: int = 256, dropout=(0.2, 0.3)):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
        self.net = nn.Sequential(nn.Dropout(dropout[0]), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout[1]), nn.Linear(hidden, n_cls))

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.w.detach().float(), 0)

    def forward(self, x):  # x: (B, L, D)
        a = torch.softmax(self.w, 0).to(x.dtype)
        return self.net((a[None, :, None] * x).sum(1))


# ---------------------------------------------------------------------------------------
# Gövde (backbone)
# ---------------------------------------------------------------------------------------
def weights_file(path: Path) -> Path | None:
    for n in ("model.safetensors", "pytorch_model.bin"):
        if (path / n).exists():
            return path / n
    return None


def backbone_checksum(path: str | Path) -> dict:
    """Ağırlık ve config SHA-256 (büyük dosya için boyut+mtime anahtarlı önbellek)."""
    path = Path(path)
    wf = weights_file(path)
    if wf is None:
        raise FileNotFoundError(f"{path} içinde model.safetensors/pytorch_model.bin yok. "
                                "Hazırlamak için: python src/convert_wavlm.py --download")
    st = wf.stat()
    cache_p = path / ".ser_checksums.json"
    key = f"{wf.name}:{st.st_size}:{int(st.st_mtime)}"
    try:
        cache = json.loads(cache_p.read_text())
        if cache.get("key") == key:
            return cache["value"]
    except Exception:  # noqa: BLE001
        pass
    h = hashlib.sha256()
    with open(wf, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    val = {"weights_file": wf.name, "weights_sha256": h.hexdigest(),
           "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest()}
    src = path / "conversion.json"
    if src.exists():
        val["conversion"] = json.loads(src.read_text())
    try:
        cache_p.write_text(json.dumps({"key": key, "value": val}))
    except OSError:
        pass
    return val


def load_backbone(path: str | Path, layerdrop: float = 0.0, mask_time_prob: float = 0.0,
                  hf_overrides: dict | None = None):
    from transformers import AutoConfig, AutoModel
    p = str(path)
    if not Path(p).exists():
        raise FileNotFoundError(
            f"Gövde bulunamadı: {p}. `microsoft/wavlm-large` (Hugging Face) farklı bir kontrol noktasıdır ve "
            "sessizce yerine kullanılmaz. Hazırlamak için: python src/convert_wavlm.py --download")
    cfg = AutoConfig.from_pretrained(p)
    cfg.layerdrop = float(layerdrop)
    cfg.mask_time_prob = float(mask_time_prob)
    cfg.apply_spec_augment = mask_time_prob > 0
    for k, v in (hf_overrides or {}).items():  # ör. hidden_dropout, attention_dropout (fine-tune)
        if not hasattr(cfg, k):
            raise ValueError(f"gövde config'inde '{k}' yok")
        setattr(cfg, k, v)
    from transformers.utils import logging as hf_logging
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()  # maskeleme kapalıyken masked_spec_embed'in kullanılmaması beklenir
    try:
        return AutoModel.from_pretrained(p, config=cfg)
    finally:
        hf_logging.set_verbosity(prev)


def masked_mean_std(h: torch.Tensor, mask: torch.Tensor | None):
    """h: (L, B, T, D); mask: (B, T) bool -> (B, L, 2D). std yanlı (eski hatla aynı: torch.std unbiased)."""
    if mask is None:
        return torch.cat([h.mean(2), h.std(2)], -1).transpose(0, 1)
    m = mask[None, :, :, None].to(h.dtype)
    n = m.sum(2).clamp_min(2.0)
    mean = (h * m).sum(2) / n
    var = (((h - mean[:, :, None]) ** 2) * m).sum(2) / (n - 1)
    return torch.cat([mean, var.clamp_min(0).sqrt()], -1).transpose(0, 1)


class SERModel(nn.Module):
    def __init__(self, backbone, n_cls: int, hidden: int = 256, dropout=(0.2, 0.3), norm: str = "layernorm",
                 layers: list[int] | None = None):
        super().__init__()
        self.backbone = backbone
        n_hidden = backbone.config.num_hidden_layers + 1
        self.layers = list(range(n_hidden)) if not layers else list(layers)
        dim = 2 * backbone.config.hidden_size
        self.norm_kind = norm
        if norm == "zscore":
            self.register_buffer("mu", torch.zeros(len(self.layers), dim))
            self.register_buffer("sd", torch.ones(len(self.layers), dim))
        elif norm == "layernorm":
            self.ln = nn.LayerNorm(dim, elementwise_affine=False)
        else:
            raise ValueError(norm)
        self.head = WLSHead(len(self.layers), dim, n_cls, hidden, dropout)

    def frame_mask(self, attention_mask, n_frames):
        if attention_mask is None:
            return None
        return self.backbone._get_feature_vector_attention_mask(n_frames, attention_mask).bool()

    def pooled(self, wave: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.backbone(wave, attention_mask=attention_mask, output_hidden_states=True)
        if len(out.hidden_states) != self.backbone.config.num_hidden_layers + 1:
            raise RuntimeError("gizli katman sayısı eksik; eğitimde layerdrop > 0 katman atlıyor olabilir "
                               "(backbone.layerdrop: 0.0 kullanın)")
        hs = torch.stack([out.hidden_states[i] for i in self.layers], 0)  # (L, B, T, D)
        return masked_mean_std(hs.float(), self.frame_mask(attention_mask, hs.shape[2]))

    def normalize(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.norm_kind == "zscore":
            return (pooled - self.mu) / self.sd
        return self.ln(pooled)

    def forward(self, wave, attention_mask=None):
        return self.head(self.normalize(self.pooled(wave, attention_mask)))


# ---------------------------------------------------------------------------------------
# Eğitilebilir kapsam
# ---------------------------------------------------------------------------------------
def unused_backbone_params(model: SERModel) -> list[str]:
    """Forward'a katılmayan gövde parametreleri (sürüme bağlı): kapalı maskelemede masked_spec_embed;
    transformers 5'te hidden_states[-1] son LayerNorm'dan ÖNCEKİ çıktı olduğundan encoder.layer_norm.
    Bunlar dondurulur; aksi hâlde DDP 'kullanılmayan parametre' hatası verir ve 'tam' sayımı şişer."""
    bb = model.backbone
    names = []
    if hasattr(bb, "masked_spec_embed") and not (bb.config.apply_spec_augment and bb.config.mask_time_prob > 0):
        names.append("backbone.masked_spec_embed")
    p0 = next(bb.parameters())
    was = bb.training
    bb.eval()
    with torch.no_grad():
        out = bb(torch.randn(1, 8000, device=p0.device, dtype=p0.dtype), output_hidden_states=True)
    bb.train(was)
    if not torch.allclose(out.hidden_states[-1], out.last_hidden_state):
        names += [f"backbone.encoder.layer_norm.{n}" for n, _ in bb.encoder.layer_norm.named_parameters()]
    return names


def set_trainable(model: SERModel, scope: str) -> dict:
    """scope: none | top:K | layers:a-b | all. Rapor: grup bazlı parametre sayıları."""
    bb = model.backbone
    unused = set(unused_backbone_params(model))
    for p in bb.parameters():
        p.requires_grad = False
    n_layers = bb.config.num_hidden_layers
    scope = (scope or "none").lower()
    if scope == "all":
        for p in bb.parameters():
            p.requires_grad = True
        if hasattr(bb, "feature_extractor"):
            bb.feature_extractor._requires_grad = True
    elif scope.startswith("top:"):
        k = int(scope.split(":")[1])
        for layer in bb.encoder.layers[n_layers - k:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in bb.encoder.layer_norm.parameters():  # son katman çıktısına uygulanır
            p.requires_grad = True
    elif scope.startswith("layers:"):
        a, b = map(int, re.match(r"layers:(\d+)-(\d+)", scope).groups())
        for layer in bb.encoder.layers[a - 1:b]:
            for p in layer.parameters():
                p.requires_grad = True
    elif scope != "none":
        raise ValueError(f"bilinmeyen trainable_scope: {scope}")
    for name, p in model.named_parameters():
        if name in unused:
            p.requires_grad = False
    return trainable_report(model, unused)


def trainable_report(model: SERModel, unused: set | None = None) -> dict:
    groups: dict[str, list[int]] = {}
    unused = unused or set()
    for name, p in model.named_parameters():
        if name in unused:
            g = "unused_in_forward"
        elif name.startswith("backbone.encoder.layers."):
            g = "encoder.layer%02d" % (int(name.split(".")[3]) + 1)
        elif name.startswith("backbone."):
            g = name.split(".")[1]
        else:
            g = name.split(".")[0]
        t = groups.setdefault(g, [0, 0])
        t[0] += p.numel()
        t[1] += p.numel() if p.requires_grad else 0
    skip = ("head", "ln", "unused_in_forward")
    bb_total = sum(v[0] for k, v in groups.items() if k not in skip)
    bb_train = sum(v[1] for k, v in groups.items() if k not in skip)
    return {"groups": {k: {"total": v[0], "trainable": v[1]} for k, v in sorted(groups.items())},
            "backbone_total": bb_total, "backbone_trainable": bb_train,
            "backbone_fully_trainable": bb_total > 0 and bb_total == bb_train,
            "unused_in_forward": sorted(unused),
            "head_trainable": groups.get("head", [0, 0])[1]}


def param_groups(model: SERModel, backbone_lr: float, head_lr: float, weight_decay: float,
                 llrd: float = 1.0) -> list[dict]:
    """Başlık ve gövde için ayrı LR; isteğe bağlı katman bazlı LR azaltma (üstten alta)."""
    L = model.backbone.config.num_hidden_layers
    buckets: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim == 1 or name.endswith(".bias")
        if not name.startswith("backbone."):
            lr = head_lr
        elif name.startswith("backbone.encoder.layers."):
            i = int(name.split(".")[3]) + 1
            lr = backbone_lr * (llrd ** (L - i))
        elif name.startswith("backbone.encoder.layer_norm"):
            lr = backbone_lr
        else:  # CNN, projeksiyon, konumsal konvolüsyon: en alt
            lr = backbone_lr * (llrd ** (L + 1))
        buckets.setdefault((lr, 0.0 if no_decay else weight_decay), []).append(p)
    return [{"params": ps, "lr": lr, "initial_lr": lr, "weight_decay": wd} for (lr, wd), ps in buckets.items()]
