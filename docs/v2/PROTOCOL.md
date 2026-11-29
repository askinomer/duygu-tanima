# v2 hattı: protokol ve tasarım kararları

Bu belge `ser/` paketinin neyi neden yaptığını özetler. Eski hat (`src/`, `results/`) değiştirilmeden
korunur; v2 sonuçları ayrı klasörlere (`data/manifests/v2`, `cache/v2`, `runs/v2`, `reports/v2`) yazılır.

## Görev ve kapsam

Sesten **algılanan** duygu (İngilizce ve Almanca). Metin/görüntü kullanılmaz. Model, kişinin gerçek iç
durumunu ölçmez. Ana sınıf sırası sabittir: `neutral, happy, sad, angry, fearful, disgust`.

## Veri profilleri

| Profil | Kaynaklar | Durum |
|---|---|---|
| `smoke` | RAVDESS + CREMA-D + EmoDB 2.0'dan ~200 kayıt | yalnız hata ayıklama, nihai sonuç değil |
| `open_baseline` | CREMA-D + RAVDESS (konuşma) + EmoDB 2.0 | açık; hedef makinede tam eğitim |
| `natural_en_de` | yukarıdakiler + MSP-Podcast etiketli Train | MSP erişimi bekleniyor |
| `research_extra` | IEMOCAP 4 sınıf, MSP-IMPROV, ESD/MEAD/Expresso katkı deneyleri | erişim/importer bekleniyor |
| `dimensional_de` | SEWA/VAM boyutsal regresyon | kapsam dışı (ana teslim için zorunlu değil) |

Kaynak envanteri: `data_sources.yaml`; etkin durum: `python -m ser.data status --config <profil>`.

## Etiket politikası (`lp-v2.0`)

- `ser/labels.py` eşlemesi; calm, boredom, surprise, contempt, other, frustration ana altı sınıfa
  **birleştirilmez**, `exclusion_reason=label_not_in_main6:<etiket>` ile dışlanır (satır manifestte kalır).
- CREMA-D: `intended_label` dosya adından, `perceived_label` yalnız sesten oylama (summaryTable
  `VoiceVote`). Varsayılan eğitim etiketi amaçlanan etikettir; `label_source: perceived_voice` ayrı
  deney olarak seçilebilir. Eşit oylar etiket uydurmaz.
- EmoDB 2.0: yalnız `wav/`; `laryngo/` asla. `annotation_confidence`, `naturalness` korunur;
  `subset=gold535|ambiguous281`. Güven eşiğiyle test kolaylaştırılmaz.
- MSP-Podcast: birincil kategori (consensus) hard label; Test3 etiketleri gizli olduğundan dışlanır.
- IEMOCAP: ayrı 4 sınıflı benchmark (`iemocap4-v1`): exc→happy açıkça; fru→angry yapılmaz.

## Ön işleme (`ser/audio.py`, sürüm v2)

Eğitim, değerlendirme, CLI ve arayüz aynı `AudioProcessor`'ı kullanır: çözme → sonluluk/süre/kırpılma
→ 16 kHz (soxr_hq) → seviye → Silero VAD (sürüm ve model SHA-256 imzada) → konuşma başı/sonu 0,25 sn
kenar payıyla kırpma (iç duraklamalar silinmez) → 8 sn pencereler (4 sn kaydırma) → pencere başına
sıfır ortalama/birim varyans. Ön işleme imzasının özeti manifestte ve model artefaktında saklanır;
çıkarımda farklı imza (ör. başka VAD sürümü) **reddedilir**.

Uzun kayıtlar gizlice kesilmez: pencere logitleri uzunlukla ağırlıklı ortalanır; pencerelerde farklı
duygular görülürse arayüz bunu belirtir. Eğitimde uzun kayıttan her epoch rastgele 8 sn'lik kesit alınır
(zayıf etiket: pencere etiketi kayıttan miras); metrikler kayıt düzeyindedir.

Kalite kapıları: `invalid`, `too_short` (<0,3 sn), `too_long` (>120 sn, başlıktan çözmeden önce),
`silent`, `no_speech`, `too_little_speech` (çıkarımda <1 sn konuşma; eğitim verisinde <0,3 sn).
Bu durumlarda model çalıştırılmaz. Eşikler başlangıç değerleridir, doğruluk garantisi değildir.

## Bölmeler ve sızıntı

- Önce bölme, sonra artırma/pencereleme. Grup = konuşmacı (ikili oturumlu korpuslarda oturum).
- Tekilleştirme: kaynak dosya SHA-256 + kanonik 16 kHz PCM16 SHA-256. Aynı PCM'e sahip kayıtların
  grupları birleştirilir (korpuslar arası da) ve aynı bölmeye düşer; çelişen zorlamalar hata verir.
  Yalnız birebir kopyalar yakalanır; algısal benzerlik araması yapılmaz (bilinen sınırlama).
- **Deploy bölmesi (B)**: RAVDESS sabit (test 01–04, calib 05–06, val 07–10, train 11–24);
  EmoDB sabit (test 03+08, val 10+09, calib 11, train 12–16); diğerleri cinsiyet tabakalı, tohumla sabit
  kotalar (test %15, val %10, calib %10). MSP resmi bölümleri korunur (Development → grup bazlı val/calib).
- **Eski benchmark (A)**: RAVDESS 8 sınıf 6 konuşmacı katı; çapraz korpus RAVDESS 6 / EmoDB 5 kat,
  kaynakta grup bazlı model seçimi, hedefte tüm gruplar test (katlar zorla eşleştirilmez).
- `python -m ser.data audit` bölmeler arası konuşmacı/grup/kopya/kayıt kesişimini denetler; boş değilse
  çıkış kodu 2.

## Model ve eğitim

- **Dondurulmuş**: 25 katman ortalama+std (2048) → eğitim kümesinden z-skor → WLS + MLP (256, dropout
  0,2/0,3), AdamW 1e-3. Özellikler `cache/v2/features/<anahtar>` altında float16 memmap; anahtar gövde
  ağırlık özeti + ön işleme + manifest + kayıt listesi + artırma ayarından türetilir, uyuşmazsa reddedilir.
- **Kısmi**: `top:K` üst transformer katmanları açık, gövde dalga formundan gerçek forward ile
  (önbellek eşdeğerliği varsayılmaz). **Tam**: CNN dahil forward'a katılan tüm gövde parametreleri açık;
  `trainable_params.json` grup sayılarını kaydeder, donmuş parametre varsa "tam" koşu başlamaz.
- transformers 5'te `hidden_states[-1]` son LayerNorm'dan **önceki** çıktıdır (4.x'te sonrası). Forward'a
  katılmayan parametreler (bu LayerNorm, kapalı maskelemede `masked_spec_embed`) çalışma anında tespit
  edilip dondurulur ve raporlanır. Bu yüzden transformers ana sürümü sabittir (`>=5,<6`).
- Karışık hassasiyet: CUDA'da bf16 (destek yoksa fp16 + GradScaler); gradient checkpointing; microbatch
  CUDA'da bellek denemesiyle seçilir, etkili batch birikimle tamamlanır. Çoklu GPU: `torchrun` + DDP.
- Örnekleme: kaynak (korpus) dengeli, korpus olasılığı ∝ n^0,5; sınıf ağırlıkları [1/3, 3] aralığına
  kırpılır. Karşılaştırması: `experiments/e6_count_sampling.yaml`.
- Checkpoint: her epoch ve `checkpoint_every_steps` adımda `last.pt` (model, AdamW, zamanlayıcı,
  GradScaler, RNG, epoch içi konum). Aynı komut tekrar çalıştırılınca sürer; config değiştiyse reddeder.

## Model seçimi ve değerlendirme

- Seçim ölçütü `validation_macro_uar_by_corpus`: doğrulamadaki her korpusun UAR'ı (o korpusta desteği
  olan sınıflar üzerinden) eşit ağırlıkla ortalanır. Test kümesine eğitimde bakılmaz.
- Raporlar: dil, korpus, sınıf bazında acc/UAR/macro-F1/precision/recall/support, karışıklık matrisi,
  konuşmacı/grup düzeyinde bootstrap %95 GA. Testte olmayan sınıflar "eksik" yazılır, UAR'a katılmaz.
- Ana karşılaştırmalar üç tohumla (42, 123, 2026); `ser.report` hepsini ortalama ± std verir, en iyi tek
  tohum seçilmez.

## Kalibrasyon ve cevap vermeme

- Sıcaklık ölçekleme yalnız `calib` bölmesinde (LBFGS, log T). NLL/Brier/ECE ve güvenilirlik grafiği.
- Belirsizlik ölçütü ve hedef kapsama config'te önceden ilan edilir (`max_prob`, %85); eşik kalibrasyon
  kümesinden bulunur. Testte: kapsama, kabul edilenlerde acc/UAR, reddedilen ve toplam hata sayıları.
- Kalibrasyon yoksa arayüz skorları "model skoru" olarak gösterir.

## Arayüz

`/` sade deneme ekranı (yükle / kaydet / tek "Analiz et" / sonuç / "Diğer tahminler"), `/presentation`
eski kapsamlı sunum. Sunucu yalnız loopback'te başlar, aynı anda tek tahmin (ikincisi 429), 25 MB yükleme
ve 120 sn süre sınırı, ses diske yazılmaz. Yeni dosya seçilince önceki sonuç ve bekleyen istek iptal edilir.
