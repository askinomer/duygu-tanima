"""Gradio demosu: mikrofon veya dosya -> duygu olasılıkları.

Demo modeli: dondurulmuş WavLM-Large + ağırlıklı katman toplamı + MLP,
RAVDESS + EmoDB ortak 6 sınıf üzerinde eğitilmiş (bkz. train_demo_model.py).

Kullanım:
    python src/app_gradio.py                       # http://127.0.0.1:7860
    python src/app_gradio.py --share               # Colab'de herkese açık geçici link
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402

from common import PRETRAINED  # noqa: E402
from emotion_recognizer import DEFAULT_HEAD, EmotionRecognizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=str(PRETRAINED / "wavlm-large-hf"),
                    help="yerel klasör ya da 'microsoft/wavlm-large'")
    ap.add_argument("--head", default=str(DEFAULT_HEAD))
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    rec = EmotionRecognizer(args.backbone, args.head)

    def predict(audio):
        if audio is None:
            return {}
        sr, y = audio
        return rec(y, sr)

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Audio(sources=["microphone", "upload"], type="numpy",
                        label="Bir cümle söyleyin veya ses dosyası yükleyin"),
        outputs=gr.Label(num_top_classes=6, label="Tahmin edilen duygu"),
        title="Konuşmadan Duygu Tanıma",
        description=("WavLM-Large (dondurulmuş) + ağırlıklı katman toplamı. RAVDESS (İngilizce) ve "
                     "EmoDB (Almanca) oyuncu kayıtlarıyla eğitildi; 6 sınıf: nötr, mutlu, üzgün, "
                     "öfkeli, korkmuş, tiksinmiş. Doğal konuşmada ve Türkçede başarı düşebilir."),
        flagging_mode="never",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
