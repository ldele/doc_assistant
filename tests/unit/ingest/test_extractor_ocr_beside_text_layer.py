"""OCR adds text only where a PDF page has none (KI-102, plan 0.8.1 session 3b).

PyMuPDF4LLM OCRs a page it judges a scan, after taking the legible text off a copy of it. On a
scan whose text layer is drawn over the page image the words stay in the image, so OCR read each
one again and the markdown held every line twice. `_ocr_beside_text_layer` paints the legible
spans white before OCR reads the copy. These tests make that page: a line rendered into a full-page
image, and the same line drawn as text over it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest

from doc_assistant.ingest import extractors
from doc_assistant.ingest.extractors import (
    _ocr_options,
    _ocr_regions,
    _scan_text_layer,
    extract_pdf_pymupdf,
)

LINES = (
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Registration aligns two images of the same brain taken at different times.",
)


def _scan_with_text_layer(path: Path, *, layer: bool = True) -> Path:
    """One page: ``LINES`` rendered into a full-page image (the scan), and, when ``layer``, the
    same lines drawn as text over it at the same place (the text layer)."""
    source = pymupdf.open()
    drawn = source.new_page()
    for i, line in enumerate(LINES):
        drawn.insert_text((72, 100 + 20 * i), line, fontsize=11)
    scan = drawn.get_pixmap(dpi=200)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=scan)
    if layer:
        for i, line in enumerate(LINES):
            page.insert_text((72, 100 + 20 * i), line, fontsize=11)
    doc.save(path)
    return path


_needs_tesseract = pytest.mark.skipif(
    extractors.tesseract_data() is None, reason="Tesseract is not installed: no OCR runs"
)


@_needs_tesseract
def test_a_scan_with_a_drawn_text_layer_is_read_once(tmp_path: Path) -> None:
    text = extract_pdf_pymupdf(_scan_with_text_layer(tmp_path / "scan.pdf"))
    for line in LINES:
        assert text.count(line) == 1, text


@_needs_tesseract
def test_a_scan_with_no_text_layer_is_still_read_by_ocr(tmp_path: Path) -> None:
    text = extract_pdf_pymupdf(_scan_with_text_layer(tmp_path / "scan.pdf", layer=False))
    assert "quick brown fox" in text


def test_only_a_scan_text_layer_is_painted_out(tmp_path: Path) -> None:
    scan = pymupdf.open(_scan_with_text_layer(tmp_path / "scan.pdf"))
    assert len(_scan_text_layer(scan[0])) == len(LINES)
    # A digital page: two lines of body text, and one label drawn on a small figure image.
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(LINES):
        page.insert_text((72, 100 + 20 * i), line, fontsize=11)
    figure = pymupdf.Rect(72, 300, 272, 450)
    page.insert_image(figure, pixmap=scan[0].get_pixmap(dpi=50))
    page.insert_text((80, 320), "Panel A", fontsize=9)
    assert _scan_text_layer(page) == []


def test_drawn_text_is_legible_and_an_invisible_layer_is_replaced(tmp_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Drawn text on the page.", fontsize=11)
    page.insert_text((72, 200), "An invisible OCR layer.", fontsize=11, render_mode=3)
    legible, replaced = _ocr_regions(page, keep_ocr_text=False)
    assert len(legible) == 1 and len(replaced) == 1
    legible, replaced = _ocr_regions(page, keep_ocr_text=True)
    assert len(legible) == 2 and not replaced


def _no_tesseract() -> str:
    """``pymupdf.get_tessdata`` without Tesseract: it raises, it never returns None."""
    raise RuntimeError("No tessdata specified and Tesseract is not installed")


@pytest.fixture
def fresh_tesseract_lookup() -> Iterator[None]:
    extractors.tesseract_data.cache_clear()
    yield
    extractors.tesseract_data.cache_clear()


@pytest.mark.usefixtures("fresh_tesseract_lookup")
def test_without_tesseract_no_ocr_function_is_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pymupdf, "get_tessdata", _no_tesseract)
    assert _ocr_options() == {}
    extractors.tesseract_data.cache_clear()
    monkeypatch.setattr(pymupdf, "get_tessdata", lambda: "tessdata/")
    assert _ocr_options() == {"ocr_function": extractors._ocr_beside_text_layer}


@pytest.mark.usefixtures("fresh_tesseract_lookup")
def test_a_digital_pdf_is_read_on_a_machine_without_tesseract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pymupdf, "get_tessdata", _no_tesseract)
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(LINES):
        page.insert_text((72, 100 + 20 * i), line, fontsize=11)
    doc.save(tmp_path / "digital.pdf")
    text = extract_pdf_pymupdf(tmp_path / "digital.pdf")
    assert all(line in text for line in LINES), text
