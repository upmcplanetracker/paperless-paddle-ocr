"""Image handling: BGR conversion, size caps, EXIF rotation, multi-page TIFF, PDF rendering."""

from __future__ import annotations

import io
import logging
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from PIL import Image

from worker import configuration, imaging, paddle_engine, recognition

# --- to_bgr_array ---------------------------------------------------------


@pytest.mark.parametrize("mode", ["RGB", "L", "1", "P", "RGBA", "LA", "CMYK", "I;16", "I", "F"])
def test_every_mode_becomes_3_channel_uint8(mode):
    image = Image.new(mode, (8, 6))
    arr = imaging.to_bgr_array(image)
    assert arr.shape == (6, 8, 3)
    assert arr.dtype == np.uint8
    assert arr.flags["C_CONTIGUOUS"]


def test_rgb_is_reordered_to_bgr():
    arr = imaging.to_bgr_array(Image.new("RGB", (2, 2), (255, 0, 0)))
    assert arr[0, 0].tolist() == [0, 0, 255]


def test_transparency_is_flattened_onto_white():
    arr = imaging.to_bgr_array(Image.new("RGBA", (2, 2), (0, 0, 0, 0)))
    assert arr[0, 0].tolist() == [255, 255, 255]


def test_16_bit_grayscale_is_scaled_not_clipped():
    image = Image.fromarray(np.array([[0, 65535]], dtype=np.uint16))
    arr = imaging.to_bgr_array(image)
    assert arr[0, 0].tolist() == [0, 0, 0]
    assert arr[0, 1].tolist() == [255, 255, 255]


def test_grayscale_scan_reaches_predict_as_bgr():
    seen = []

    class Engine:
        def predict(self, arr):
            seen.append(arr)
            return [{"rec_texts": ["hi"], "rec_scores": [0.9]}]

    assert paddle_engine.ocr_image(Engine(), Image.new("L", (4, 4), 200)) == ("hi", 0.9)
    assert seen[0].shape == (4, 4, 3)


# --- size caps ---------------------------------------------------------------


def test_capped_scale():
    assert imaging.capped_scale(100, 100, 0) == 1.0
    assert imaging.capped_scale(100, 100, 20_000) == 1.0
    assert imaging.capped_scale(200, 200, 10_000) == pytest.approx(0.5)


def test_fit_image_scales_oversized_images(monkeypatch):
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 10_000)
    source = Image.new("RGB", (400, 100))
    fitted = imaging.fit_image(source)
    assert fitted.width * fitted.height <= 10_000
    assert fitted is not source


def test_fit_image_applies_exif_rotation(monkeypatch):
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 0)
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW to display
    buf = io.BytesIO()
    Image.new("RGB", (40, 20)).save(buf, "JPEG", exif=exif.tobytes())
    with Image.open(io.BytesIO(buf.getvalue())) as source:
        assert imaging.fit_image(source).size == (20, 40)


def test_fit_image_never_returns_the_source_image(monkeypatch):
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 0)
    source = Image.new("RGB", (4, 4))
    assert imaging.fit_image(source) is not source


# --- multi-page images -------------------------------------------------------


def _tiff(pages: int) -> bytes:
    frames = [Image.new("L", (10, 10), 10 * i) for i in range(pages)]
    buf = io.BytesIO()
    frames[0].save(buf, "TIFF", save_all=True, append_images=frames[1:])
    return buf.getvalue()


@pytest.fixture
def fake_ocr(monkeypatch):
    calls = []
    monkeypatch.setattr(paddle_engine, "get_ocr_engine", lambda *_a: None)

    def ocr_image(_engine, image):
        calls.append(image.size)
        return f"page{len(calls)}", None

    monkeypatch.setattr(paddle_engine, "ocr_image", ocr_image)
    return calls


def test_every_tiff_page_is_ocrd(fake_ocr):
    text = recognition.extract_text(_tiff(3), "image/tiff", doc_id=1)
    assert len(fake_ocr) == 3
    assert text == "page1\n\npage2\n\npage3"


def test_single_image_is_ocrd_once(fake_ocr):
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, "PNG")
    assert recognition.extract_text(buf.getvalue(), "image/png") == "page1"
    assert len(fake_ocr) == 1


# --- PDF rendering -------------------------------------------------------------


class _FakePage:
    def __init__(self, width_pt, height_pt):
        self.rect = SimpleNamespace(width=width_pt, height=height_pt)
        self.zooms = []

    def get_pixmap(self, matrix, alpha):
        zoom = matrix
        self.zooms.append(zoom)
        w, h = int(self.rect.width * zoom), int(self.rect.height * zoom)
        return SimpleNamespace(n=3, width=w, height=h, samples=bytes(w * h * 3))


class _FakeDoc:
    def __init__(self, pages):
        self.pages = pages
        self.page_count = len(pages)

    def __getitem__(self, i):
        return self.pages[i]

    def close(self):
        pass


@pytest.fixture
def fake_pdf(monkeypatch):
    def install(pages):
        doc = _FakeDoc(pages)
        monkeypatch.setattr(pymupdf, "open", lambda **_k: doc)
        monkeypatch.setattr(pymupdf, "Matrix", lambda zx, _zy: zx)
        return doc

    return install


def test_normal_pdf_page_renders_at_configured_dpi(monkeypatch, fake_pdf):
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 50_000_000)
    page = _FakePage(612, 792)  # US Letter
    fake_pdf([page])
    [(num, image)] = list(imaging.iter_pdf_page_images(b"%PDF", 200))
    assert num == 1
    assert page.zooms == [pytest.approx(200 / 72)]
    assert image.mode == "RGB"
    assert image.size == (int(612 * 200 / 72), int(792 * 200 / 72))


def test_oversized_pdf_page_is_rendered_smaller(monkeypatch, fake_pdf, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 1_000_000)
    page = _FakePage(14400, 14400)  # 200 x 200 inches, the PDF maximum
    fake_pdf([page])
    [(_, image)] = list(imaging.iter_pdf_page_images(b"%PDF", 200, doc_id=5))
    assert image.width * image.height <= 1_000_000
    assert "rendering at" in caplog.text
