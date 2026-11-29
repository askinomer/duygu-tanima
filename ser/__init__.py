"""v2 konuşmadan duygu tanıma hattı (İngilizce + Almanca).

Eski deney hattı (src/) ve sonuçları (results/) değiştirilmeden korunur. Bu paket yeni,
izlenebilir veri/eğitim/değerlendirme hattını içerir. Komutlar repo kökünden çalıştırılır:

    python -m ser.doctor --config configs/v2/natural_en_de.yaml
    python -m ser.data prepare --config configs/v2/open_baseline.yaml
    python -m ser.train --config configs/v2/smoke.yaml
"""
__version__ = "2.0.0"
