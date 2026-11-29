"""Demo modeliyle tek bir kayıt için duygu tahmini.

Gradio demosu (app_gradio.py) ve yerel sunum arayüzü (ui/server.py) aynı sınıfı kullanır.
Model: dondurulmuş WavLM-Large + ağırlıklı katman toplamı + MLP (bkz. train_demo_model.py).
"""
from __future__ import annotations

import librosa
import numpy as np
import torch

from common import ROOT, SR, TR_NAMES
from ssl_extract import forward_all, load_backbone
from ssl_heads import WLSHead

DEFAULT_HEAD = ROOT / "models" / "demo_wavlm_wls_common6.pt"


class EmotionRecognizer:
    def __init__(self, backbone: str, head_path=DEFAULT_HEAD):
        ck = torch.load(head_path, map_location="cpu", weights_only=False)  # kendi ürettiğimiz dosya
        self.classes = ck["classes"]
        self.mu, self.sd = ck["mu"], ck["sd"]
        self.head = WLSHead(self.mu.shape[1], self.mu.shape[2], len(self.classes))
        self.head.load_state_dict(ck["state"])
        self.head.eval()
        self.layer_weights = torch.softmax(self.head.w.detach(), 0).tolist()
        self.backbone = load_backbone(backbone)

    @staticmethod
    def _prepare(y: np.ndarray, sr: int):
        """Mono, [-1, 1], 16 kHz; eğitimdeki gibi baş/son sessizliği kırpılır."""
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if y.size and np.abs(y).max() > 1.0:  # Gradio int16 döndürebilir
            y = y / 32768.0
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        # eğitimdeki (prepare_data.py) ile aynı çerçeve ayarları
        yt, (a, b) = librosa.effects.trim(y, top_db=30, frame_length=1024, hop_length=256)
        if len(yt) >= SR // 2:
            return y, yt, (int(a), int(b))
        return y, y, (0, len(y))

    def analyze(self, y: np.ndarray, sr: int) -> dict:
        full, used, (a, b) = self._prepare(y, sr)
        pooled, _ = forward_all(self.backbone, used, [])
        z = (pooled[None] - self.mu) / self.sd
        with torch.no_grad():
            p = torch.softmax(self.head(torch.from_numpy(z.astype(np.float32))), -1)[0].numpy()
        return {"classes": list(self.classes), "probs": [float(v) for v in p],
                "duration": len(full) / SR, "trim": [a / SR, b / SR], "used": len(used) / SR}

    def __call__(self, y: np.ndarray, sr: int) -> dict:
        r = self.analyze(y, sr)
        return {TR_NAMES[c]: v for c, v in zip(r["classes"], r["probs"])}
