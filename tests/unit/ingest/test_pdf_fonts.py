"""Two letters printed as one glyph are both read (KI-118, `ingest.pdf_fonts`)."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from doc_assistant.ingest import pdf_fonts
from doc_assistant.ingest.extractors import extract_pdf_pymupdf

#: `!` prints *Qu* as one glyph, `"` prints *Th*, `#` prints *fi*: a font's own encoding.
ENCODING = "<</Type/Encoding/Differences[33/Q_u/T_h/f_i]>>"
TEXT = '!ery "is #nds'
UNICODE_MAP = (
    b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def "
    b"/CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange "
    b"1 beginbfchar <21> <0058> endbfchar endcmap end end"
)


def _pdf(path: Path, *, joined: bool = True, own_map: bool = False, pages: int = 1) -> Path:
    doc = pymupdf.open()
    for name in ("helv", "tiro")[:pages]:  # each page its own font
        page = doc.new_page()
        font = page.insert_font(fontname=name)
        page.insert_text((72, 100), TEXT if joined else "Query This finds", fontname=name)
        if joined:
            doc.xref_set_key(font, "Encoding", ENCODING)
        if own_map:
            xref = doc.get_new_xref()
            doc.update_object(xref, "<<>>")
            doc.update_stream(xref, UNICODE_MAP)
            doc.xref_set_key(font, "ToUnicode", f"{xref} 0 R")
    doc.save(path)
    doc.close()
    return path


def _words(doc: pymupdf.Document, page: int = 0) -> list[str]:
    return [w[4] for w in doc[page].get_text("words")]


def test_mupdf_still_cuts_such_a_glyph_to_its_first_letter(tmp_path: Path) -> None:
    """What the module is for. If this fails, MuPDF reads them itself and the module can go."""
    with pymupdf.open(_pdf(tmp_path / "a.pdf")) as doc:
        assert _words(doc)[:2] == ["Qery", "Tis"]


def test_both_letters_are_read(tmp_path: Path) -> None:
    with pdf_fonts.open_pdf(_pdf(tmp_path / "a.pdf")) as doc:
        assert _words(doc)[:2] == ["Query", "This"]


def test_only_the_glyphs_that_are_cut_are_given_a_map() -> None:
    """*fi* and its like are read whole already, and the text of a page that has only them must
    not move."""
    assert pdf_fonts.joined_letters(ENCODING) == {33: "Qu", 34: "Th"}
    assert pdf_fonts.joined_letters("<</Differences[1/f_i/f_f_l 7/a/T_h.alt/Q_u]>>") == {9: "Qu"}
    assert pdf_fonts.joined_letters("/WinAnsiEncoding") == {}


def test_a_font_that_says_what_its_glyphs_stand_for_is_believed(tmp_path: Path) -> None:
    with pymupdf.open(_pdf(tmp_path / "a.pdf", own_map=True)) as doc:
        assert pdf_fonts.mend_fonts(doc) == 0


def test_only_the_asked_pages_fonts_are_looked_at(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "a.pdf", pages=2)
    with pdf_fonts.open_pdf(path, pages=[1]) as doc:
        assert _words(doc, 1)[0] == "Query"
        assert _words(doc, 0)[0] == "Qery"
    with pdf_fonts.open_pdf(path, pages=[-1, 9]) as doc:  # a page the file does not have
        assert _words(doc, 0)[0] == "Qery"


def test_the_file_is_not_written(tmp_path: Path) -> None:
    path = _pdf(tmp_path / "a.pdf")
    before = path.read_bytes()
    pdf_fonts.open_pdf(path).close()
    assert path.read_bytes() == before


def test_a_damaged_font_costs_only_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(encoding: str) -> dict[int, str]:
        raise ValueError("no such object")

    monkeypatch.setattr(pdf_fonts, "joined_letters", broken)
    with pdf_fonts.open_pdf(_pdf(tmp_path / "a.pdf")) as doc:
        assert _words(doc)[0] == "Qery"


def test_the_stored_text_has_both_letters(tmp_path: Path) -> None:
    assert "Query This" in extract_pdf_pymupdf(_pdf(tmp_path / "a.pdf"))


def test_a_pdf_without_such_glyphs_is_read_from_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf4llm

    path = _pdf(tmp_path / "a.pdf", joined=False)
    read: list[object] = []
    monkeypatch.setattr(
        pymupdf4llm, "to_markdown", lambda source, **_: read.append(source) or "Query This finds"
    )
    extract_pdf_pymupdf(path)
    assert read == [str(path)]


def _damaged() -> list[bytes]:
    """A one-page PDF, once for each of its objects made unreadable in place."""
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Still read")
    raw = doc.tobytes()
    out = []
    for found in re.finditer(rb"\d+ 0 obj", raw):
        end = raw.index(b"endobj", found.start())
        junk = b"]]>> >>".ljust(end - found.end())[: end - found.end()]
        out.append(raw[: found.end()] + junk + raw[end:])
    return out


def test_a_damaged_object_costs_no_document_its_text() -> None:
    """Listing the fonts reads objects the page does not need, and one of them may be damaged."""
    still_read = 0
    for raw in _damaged():
        doc = pymupdf.open("pdf", raw)
        assert pdf_fonts.mend_fonts(doc) == 0
        assert pdf_fonts.mend_fonts(doc, pages=range(len(doc))) == 0
        assert pdf_fonts.mended_copy(doc) is None
        still_read += len(doc) > 0 and "Still read" in doc[0].get_text()
    assert still_read  # some of them do read, so the check above is not empty


def test_a_mended_pdf_that_cannot_be_written_is_read_from_its_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Unwritable:
        name = "x.pdf"

        def tobytes(self) -> bytes:
            raise RuntimeError("cannot write")

    monkeypatch.setattr(pdf_fonts, "mend_fonts", lambda doc: 1)
    assert pdf_fonts.mended_copy(Unwritable()) is None
