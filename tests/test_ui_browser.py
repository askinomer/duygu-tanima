"""Tarayıcı testi (Playwright kuruluysa): yükle -> analiz -> sonuç; hata -> yeniden dene;
yeni dosya -> eski sonuç temizlenir; mikrofon izni reddi."""
import io

import numpy as np
import pytest
import soundfile as sf

pw = pytest.importorskip("playwright.sync_api", reason="playwright yok")

from tests.conftest import speechlike  # noqa: E402
from tests.test_server import FakePredictor, start  # noqa: E402


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            try:
                b = p.chromium.launch(channel="chrome")
            except Exception as e:  # noqa: BLE001
                pytest.skip(f"tarayıcı başlatılamadı: {e}")
        yield b
        b.close()


def _files(tmp_path):
    a = tmp_path / "konusma.wav"
    sf.write(a, speechlike(1, 160), 16000)
    s = tmp_path / "sessiz.wav"
    sf.write(s, np.zeros(32000, np.float32), 16000)
    return a, s


def test_upload_analyze_retry_and_clear(browser, tmp_path):
    a, s = _files(tmp_path)
    srv, url = start(FakePredictor(fail_first=True))
    errs = []
    try:
        pg = browser.new_page()
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(url + "/")
        pg.wait_for_selector("#model-text:has-text('hazır')")
        assert pg.is_disabled("#analyze-btn")
        pg.set_input_files("#file", str(a))
        pg.wait_for_function("!document.getElementById('analyze-btn').disabled")
        pg.click("#analyze-btn")
        pg.wait_for_selector("#input-err:not([hidden])")
        assert "Tekrar" in pg.inner_text("#input-err") and pg.is_hidden("#result")
        pg.click("#analyze-btn")  # yeniden dene
        pg.wait_for_selector("#result:not([hidden])")
        assert pg.inner_text("#label") == "Mutlu"
        assert "kalibre edilmemiş" in pg.text_content("#score-note")
        pg.set_input_files("#file", str(s))  # yeni dosya: eski sonuç gitmeli
        pg.wait_for_selector("#result", state="hidden")
        pg.wait_for_function("!document.getElementById('analyze-btn').disabled")
        pg.click("#analyze-btn")
        pg.wait_for_selector("#result:not([hidden])")
        assert pg.inner_text("#label") == "Konuşma algılanamadı"
        assert errs == []
    finally:
        srv.shutdown()


def test_microphone_permission_denied(browser):
    srv, url = start(FakePredictor())
    try:
        ctx = browser.new_context(permissions=[])
        pg = ctx.new_page()
        pg.add_init_script("""navigator.mediaDevices.getUserMedia = () =>
            Promise.reject(new DOMException('denied', 'NotAllowedError'));""")
        pg.goto(url + "/")
        pg.click("#rec-btn")
        pg.wait_for_selector("#input-err:not([hidden])")
        assert "Mikrofon izni verilmedi" in pg.inner_text("#input-err")
        assert pg.is_disabled("#analyze-btn")
        ctx.close()
    finally:
        srv.shutdown()
