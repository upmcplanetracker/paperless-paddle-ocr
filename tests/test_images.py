"""Image handling: BGR conversion, size caps, EXIF rotation, multi-page TIFF, PDF rendering."""

from __future__ import annotations

import io
import logging

import numpy as np
import pytest
from pdfs import image as picture
from pdfs import make_pdf, text
from PIL import Image, UnidentifiedImageError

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


@pytest.mark.parametrize(
    ("mode", "clear", "ink"), [("L", 0, 1), ("RGB", (0, 0, 0), (0, 0, 1)), ("1", 0, 1), ("P", 0, 1)]
)
def test_a_transparent_color_is_flattened_onto_white(mode, clear, ink):
    """PNG optimizers store black text on a transparent page as two near-black colors, one of them clear."""
    image = Image.new(mode, (4, 1), clear)
    image.putpixel((1, 0), ink)
    if mode == "P":
        image.putpalette([0, 0, 0, 0, 0, 1])
    data = io.BytesIO()
    image.save(data, "PNG", transparency=clear)
    with imaging.open_image(data.getvalue(), "image/png") as opened:
        (_page, frame), *_ = imaging.iter_image_frames(opened, "image/png")
        arr = imaging.to_bgr_array(frame)
    assert arr[0, 0].tolist() == [255, 255, 255]
    if mode != "1":  # its ink is white
        assert arr[0, 1].max() <= 1


@pytest.mark.parametrize("peak", [1.0, 0.4, 200.0, 65535.0])
def test_float_images_are_scaled_whatever_their_range(peak):
    """A TIFF with values from 0 to 1 came out black, and the document counted as blank."""
    values = np.array([[0.0, peak, np.nan, np.inf]], dtype=np.float32)
    arr = imaging.to_bgr_array(Image.fromarray(values))
    assert [int(v) for v in arr[0, :, 0]] == [0, 255, 0, 0]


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


def test_pdf_pages_render_at_the_configured_dpi(monkeypatch):
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 50_000_000)
    data = make_pdf(text("Hello"), "1 0 0 rg 0 0 400 200 re f", sizes=[(612, 792), (400, 200)])
    pages = list(imaging.iter_pdf_page_images(data, 200))
    assert [n for n, _ in pages] == [1, 2]
    assert [image.mode for _, image in pages] == ["RGB", "RGB"]
    assert pages[0][1].size == (1700, 2200)
    assert pages[0][1].getpixel((5, 5)) == (255, 255, 255)
    assert pages[0][1].convert("L").getextrema()[0] < 50  # the text is there
    assert pages[1][1].getpixel((50, 50)) == (255, 0, 0)  # not swapped to blue


def test_rotated_pdf_page_renders_upright():
    [(_, image)] = imaging.iter_pdf_page_images(make_pdf(text("Hello"), page="/Rotate 90"), 72)
    assert image.size == (800, 600)


def test_oversized_pdf_page_is_rendered_smaller(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="paperless-paddle-ocr")
    monkeypatch.setattr(configuration.Config, "OCR_MAX_PAGE_PIXELS", 1_000_000)
    data = make_pdf("", sizes=[(14400, 14400)])  # 200 x 200 inches, the PDF maximum
    [(_, image)] = imaging.iter_pdf_page_images(data, 200, doc_id=5)
    assert image.width * image.height <= 1_000_000
    assert "rendering at" in caplog.text


def test_pages_already_read_or_embedded_are_not_rendered(monkeypatch):
    rendered = []
    render = imaging.pdf_page.render
    monkeypatch.setattr(
        imaging.pdf_page, "render", lambda page, scale: rendered.append(page) or render(page, scale)
    )
    data = make_pdf("", "", "", "")
    pages = list(imaging.iter_pdf_page_images(data, 20, start_page=2, embedded={3: "digital"}))
    assert [n for n, _ in pages] == [2, 3, 4]
    assert pages[1][1] == "digital"
    assert len(rendered) == 2
    assert [n for n, _ in imaging.iter_pdf_page_images(data, 20, only=[4])] == [4]


def test_a_page_that_cannot_be_rendered_does_not_end_the_document(monkeypatch):
    render = imaging.pdf_page.render
    calls = []

    def flaky(page, scale):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bad page")
        return render(page, scale)

    monkeypatch.setattr(imaging.pdf_page, "render", flaky)
    [(_, first), (_, second)] = imaging.iter_pdf_page_images(make_pdf("", ""), 20)
    assert isinstance(first, RuntimeError)
    assert isinstance(second, Image.Image)


def test_damaged_pdf_is_reported(caplog):
    data = make_pdf("", "")
    assert imaging.pdf_page_count(data) == 2
    assert "damaged" not in caplog.text
    broken_index = data.replace(b"startxref\n", b"startxref\n9")
    assert imaging.pdf_page_count(broken_index) == 2
    assert "damaged" in caplog.text


def test_wrong_index_entry_does_not_blank_the_page(caplog):
    data = make_pdf(text("Hello"), sizes=[(200, 800)])
    entry = b"%010d 00000 n" % data.index(b"%d 0 obj" % (data[: data.index(b"BT /F1")].count(b" 0 obj")))
    assert entry in data
    broken = data.replace(entry, b"0000000012 00000 n")
    [(_, image)] = imaging.iter_pdf_page_images(broken, 72)
    assert image.convert("L").getextrema()[0] < 50
    assert imaging.pdf_page_count(broken) == 1
    assert "damaged" in caplog.text


def _with_orphaned_field(**kwargs):
    """A page with a black form field at (100, 100)-(200, 200), in a PDF that has no form."""
    field = (
        "<< /Type /Annot /Subtype /Widget /FT /Tx /F 4 /Rect [100 100 200 200] /AP << /N APPEARANCE 0 R >> >>"
    )
    data = make_pdf("", annots=(field,), form="0 g 0 0 2000 2000 re f", **kwargs)
    form = data[: data.index(b"/Subtype /Form")].count(b" 0 obj")
    return data.replace(b"APPEARANCE 0 R", b"%-10d 0 R" % form)


def test_field_without_a_form_is_rendered():
    [(_, image)] = imaging.iter_pdf_page_images(_with_orphaned_field(), 72)
    assert image.getpixel((150, 650)) == (0, 0, 0)


def test_drawing_an_orphaned_field_keeps_an_inherited_page_size():
    data = _with_orphaned_field(inherited="/MediaBox [0 0 1191 842]")
    [(_, image)] = imaging.iter_pdf_page_images(data, 72)
    assert image.size == (1191, 842)
    assert image.getpixel((150, 692)) == (0, 0, 0)


@pytest.mark.parametrize(
    "drawn",
    [
        picture(600, 800) + text("ABC", font="F2"),
        text("Plain") + text("ABCDEF", x=700, font="F2"),
        text("Plain") + "/G0 gs " + text("ABCDEF", y=600, font="F2"),
        text("Plain") + "/OC /OC1 BDC " + text("ABCDEF", y=600, font="F2") + "EMC\n",
    ],
    ids=["stamp-on-scan", "off-page", "transparent", "hidden-layer"],
)
def test_undrawable_text_that_does_not_matter_keeps_the_page(drawn):
    [(_, image)] = imaging.iter_pdf_page_images(make_pdf(drawn), 72)
    assert isinstance(image, Image.Image)


def test_page_whose_font_cannot_be_drawn_is_an_error_not_a_blank_page():
    [(_, result)] = imaging.iter_pdf_page_images(make_pdf(text("ABCDEF", font="F2")), 72)
    assert isinstance(result, imaging.pdf_page.UndrawableTextError)
    assert "Arial" in str(result)


def test_undrawable_letters_drawn_one_by_one_are_noticed():
    letters = "".join(text("ABCDEF"[i % 6], x=50 + 9 * i, font="F2") for i in range(40))
    [(_, result)] = imaging.iter_pdf_page_images(make_pdf(letters), 72)
    assert isinstance(result, imaging.pdf_page.UndrawableTextError)


def test_separate_spaces_are_not_mistaken_for_lost_letters():
    words = "".join(text("word", x=50 + 30 * i) + text(" ", x=75 + 30 * i) for i in range(15)) * 3
    for drawn in (words, text(" ") * 5):
        [(_, image)] = imaging.iter_pdf_page_images(make_pdf(drawn), 72)
        assert isinstance(image, Image.Image)


def test_a_few_undrawable_letters_are_logged(caplog):
    drawn = text("Plain letters " * 5) + text("AB", y=600, font="F2")
    [(_, image)] = imaging.iter_pdf_page_images(make_pdf(drawn), 72)
    assert isinstance(image, Image.Image)
    assert "2 letter(s) can't be drawn" in caplog.text


def test_invisible_ocr_layer_does_not_need_its_font():
    [(_, image)] = imaging.iter_pdf_page_images(make_pdf(text("ABCDEF", font="F2", mode=3)), 72)
    assert isinstance(image, Image.Image)


def test_pdf_cut_off_before_its_trailer_is_an_error():
    data = make_pdf("", "")
    with pytest.raises(Exception, match="Failed to load document"):
        imaging.pdf_page_count(data[: data.index(b"xref")])


# --- opening image files ------------------------------------------------------


@pytest.mark.parametrize("name", ["JPEG", "MPO", "PNG", "TIFF", "BMP", "WEBP", "GIF", "AVIF"])
def test_every_accepted_type_opens(name):
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 10, 10)).save(buf, name)
    mime = imaging.sniff_mime_type(buf.getvalue())
    assert mime in imaging.OCR_MIME_TYPES
    with imaging.open_image(buf.getvalue(), mime) as image:
        [(number, frame)] = imaging.iter_image_frames(image, mime)
        assert number == 1
        assert imaging.to_bgr_array(frame).shape == (30, 40, 3)


def test_only_the_first_gif_frame_is_a_page():
    buf = io.BytesIO()
    frames = [Image.new("RGB", (8, 8), colour) for colour in ("red", "blue")]
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:])
    with imaging.open_image(buf.getvalue(), "image/gif") as image:
        assert image.n_frames == 2
        assert imaging.image_frame_count(image, "image/gif") == 1


def test_no_other_decoder_is_tried():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    with pytest.raises(UnidentifiedImageError):
        imaging.open_image(buf.getvalue(), "image/jpeg")
