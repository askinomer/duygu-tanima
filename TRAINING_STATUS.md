# Eğitim durumu (v2)

Son güncelleme: 30 Kasım 2026. Bu dosya **gerçek** durumu yazar; yapılmamış eğitimler "hazır" diye
gösterilmez.

## Özet

| İş | Durum |
|---|---|
| v2 kod hattı (`ser/`: veri, ön işleme, özellik, eğitim, kalibrasyon, değerlendirme, arayüz) | **tamam**, 60 test |
| Duman testleri (bu Mac, Apple M4, MPS) | **tamam**, aşağıda |
| `open_baseline` veri (CREMA-D + RAVDESS + EmoDB 2.0) | **hazır** (bu Mac): 9.174 kullanılabilir kayıt, denetim geçti |
| `open_baseline` dondurulmuş eğitim | bu Mac'te tohum 42 epoch 98'de **durduruldu** (en iyi doğrulama 85,7); Colab'da yeniden çalıştırılacak |
| `open_baseline` kısmi / tam fine-tune | **yapılmadı**: `notebooks/colab_v2.ipynb` ile Colab GPU'da |
| Eski benchmark (A) ve E3/E5/E6/E7 deneyleri | **yapılmadı**: config'ler ve betik hazır |
| `natural_en_de` (MSP-Podcast) | **erişim bekleniyor** (kurumsal imzalı anlaşma) |
| IEMOCAP / MSP-IMPROV / ESD | **erişim bekleniyor**; MSP-IMPROV için importer arşiv yapısı görülünce yazılacak |
| MEAD / Expresso / CMU-MOSEI / SEWA / VAM | seçilmedi (gerekçeler `data_sources.yaml` içinde) |
| Kalibrasyon + final test | model ailesi doğrulamada seçildikten sonra |

Bu belgeye göre tam eğitim, kullanıcının belirttiği **ayrı, GPU'lu bilgisayarda** yapılacak. Bu Mac'te
yalnız hataları erken bulmak için küçük duman testleri koşuldu; onların sayıları nihai sonuç değildir.

## Bu bilgisayarda yapılan doğrulamalar

Ortam: macOS 27.2, Apple M4 (10 çekirdek, 16 GB), Python 3.14.3, torch 2.15.0 (MPS), transformers 5.24.1,
silero-vad 6.3, audb 1.15.0. (Hedef makine kendi kilit dosyasını `python -m ser.doctor --freeze` ile üretir.)

1. **Gövde**: `python src/convert_wavlm.py` yeniden çalıştırıldı: kaynak SHA-256 beklenenle aynı
   (`6fb4b3c3…f100f`), 488/488 ağırlık eşlendi (orijinal `mask_emb` artık `masked_spec_embed` olarak
   taşınıyor), dönüşüm kaydı `pretrained/wavlm-large-hf/conversion.json`.
2. **Faz 0**: eski hazır demo başlığı yeni ortak ses hattı (VAD kapıları + düzeltilmiş kırpma ayarı)
   üzerinden kendi doğrulama oyuncularında: RAVDESS UAR %86,46, EmoDB UAR %93,46. Kayıtlı değerlerle
   (%86,5 / %93,5) aynı. 280 kaydın hiçbiri "konuşma yok" diye reddedilmedi.
3. **EmoDB 2.0** audb ile indirildi (yalnız `wav/`): 816 konuşma dosyası, 0 laryngo; 535 gold dosyası eski
   kopyayla bayt düzeyinde aynı (duman alt kümesinde 31/31).
4. **Duman manifesti** (`configs/v2/smoke.yaml`, 120 kayıt; CREMA-D bu Mac'te yok, git-lfs kurulu değil):
   denetim geçti, bölmeler arası konuşmacı/grup/kopya kesişimi 0.
5. **Dondurulmuş duman eğitimi** (MPS): özellik çıkarımı 147 giriş, 11 giriş/sn; erken durdurma çalıştı.
   Eğitimdeki önbellekli logitler ile değerlendirme hattının logitleri arasındaki en büyük fark 5e-4,
   argmax %100 aynı. Kalibrasyon, test değerlendirmesi ve sentetik negatif küme uçtan uca çalıştı:
   13 negatif girdinin (sessizlik, beyaz/pembe/kahverengi gürültü, sinüs, akor, kare dalga, tık) **hiçbiri**
   duygu etiketi almadı.
6. **Tam fine-tune duman testi** (gerçek WavLM-Large, MPS, fp32, gradient checkpointing, microbatch 2):
   315.453.120 gövde parametresinin hepsi eğitilebilir, forward/backward/checkpoint çalıştı, tepe bellek
   10,3 GB. (6 adım; skorun anlamı yok.)
7. **Testler** (`python -m pytest`): adaptörler, etiket politikası, ön işleme eşitliği, stereo kanal ayrımı,
   kalite kapıları, sızıntı/kopya, metrikler, standardizasyonun yalnız train kullanması, önbellek anahtarı
   reddi, tam fine-tune gradyanları, küçük alt kümede overfit, kesinti sonrası sürdürmenin kesintisiz koşuyla
   aynı ağırlıkları vermesi, epoch içi sürdürme, artefakt ↔ değerlendirme logit eşitliği, sunucu (paralel
   istek 429, hata→yeniden dene, loopback), tarayıcı (yükle→analiz, yeni dosya eski sonucu temizler,
   mikrofon izni reddi).

## Erişim gerektiren kaynaklar (kullanıcı/kurum yapmalı)

| Kaynak | Gereken | Sonra |
|---|---|---|
| MSP-Podcast 2.0 | <https://www.lab-msp.com/MSP/MSP-Podcast.html> kurumsal imzalı akademik anlaşma | arşivi `data_external/msp_podcast/` (Audios/, Labels/) altına açın |
| IEMOCAP | <https://sail.usc.edu/iemocap/iemocap_release.htm> araştırma anlaşması | `data_external/iemocap/` |
| MSP-IMPROV | <https://www.lab-msp.com/MSP/MSP-Improv.html> | importer yazılacak |
| ESD | <https://github.com/HLTSingapore/Emotional-Speech-Data> lisans formu | `data_external/esd_en/` |
| CREMA-D | açık; git-lfs kurulmalı, README'deki kullanım formu kullanıcıya ait | `python -m ser.data download` |

## Colab ile devam

`notebooks/colab_v2.ipynb`: veri → denetim → dondurulmuş/kısmi/tam (3'er tohum) → doğrulamaya göre aile seçimi →
kalibrasyon → test. Koşular Drive'da, kesilirse defter baştan çalıştırılınca kaldığı yerden sürer.

Bu Mac'teki veri hazırlığından iki düzeltme çıktı: Silero VAD eşiği 0,5 → 0,3 (0,5 bağıran/korkan 43 kaydı
"konuşma yok" sayıyordu; 0,25–0,35 aralığında 21 sentetik negatifin hiçbiri kabul edilmedi) ve aynı sesin farklı
etiketli kopyalarının (CREMA-D'de 3 çift) dışlanması.

## Hedef bilgisayarda devam komutları

```bash
git clone https://github.com/askinomer/duygu-tanima.git && cd duygu-tanima
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup_env.sh   # CUDA sürümünü seçiciden alın
source .venv/bin/activate
python src/convert_wavlm.py --download
bash scripts/train_all.sh         # duman -> open_baseline (dondurulmuş/kısmi/tam) -> benchmark -> natural_en_de (erişim varsa)
```

Windows: `scripts\setup_env.ps1`, `scripts\train_all.ps1`. Kesilirse aynı komut kaldığı yerden sürer.
Doğrulamaya göre model seçildikten sonra:

```bash
python -m ser.calibrate --run runs/v2/open_baseline/<ad>/seed42
python -m ser.evaluate  --run runs/v2/open_baseline/<ad>/seed42 --split test --negatives synthetic --latency 200
python -m ser.report --runs runs/v2 --out reports/v2/summary.md
python -m ser.serve --run runs/v2/open_baseline/<ad>/seed42     # http://127.0.0.1:8765/
```

Son tamamlanan epoch: tam eğitim başlamadı. Bu dosyayı eğitim bilgisayarında her aşamadan sonra güncelleyin.
