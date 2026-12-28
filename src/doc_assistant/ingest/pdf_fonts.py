"""Opening a PDF so that two letters printed as one glyph are both read (KI-118).

Some fonts print two letters as one glyph and name it by joining them with ``_``: ``Q_u``, ``T_h``,
``t_t``. When the font also says which text its glyphs stand for (its ``ToUnicode`` map) both
letters are read. When it does not, MuPDF goes by the name: it knows ``f_i`` and its like,
and of any other name keeps the first letter, so *Query* is stored as *Qery*.

:func:`open_pdf` gives such a font the map it lacks, in memory and for those glyphs only, so every
reader of the page's text gets both letters: the extractor, the table finder, the search inside a
document and the mark on a cited passage. The file is never written. A PDF with no such glyph is
opened as it always was.

The whole module is hashed into the PDF fingerprint (`cache._table_fingerprint`), so a change here
re-reads every PDF.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import structlog

log = structlog.get_logger(__name__)

#: A glyph named by its letters: single letters joined with ``_`` (Adobe's rule for a ligature).
JOINED_PATTERN = r"[A-Za-z](?:_[A-Za-z])+"
#: An encoding's list of glyph names, and what it holds: a code, or the next code's name.
DIFFERENCES_PATTERN = r"/Differences\s*\[(.*?)\]"
ENTRY_PATTERN = r"/[^\s/\[\]]+|\d+"

_JOINED = re.compile(JOINED_PATTERN)
_DIFFERENCES = re.compile(DIFFERENCES_PATTERN, re.DOTALL)
_ENTRY = re.compile(ENTRY_PATTERN)

#: The map given to a font: one line per glyph, its code and the letters it stands for.
CMAP = (
    "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
    "/CMapName /Joined-Letters def\n/CMapType 2 def\n"
    "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
    "{count} beginbfchar\n{lines}\nendbfchar\n"
    "endcmap\nend\nend"
)
#: The most lines one block of a map may hold (the PDF format's own limit).
CMAP_LINES = 100


def joined_letters(encoding: str) -> dict[int, str]:
    """``{code: letters}`` for the glyphs of an encoding MuPDF would cut to their first letter."""
    from pymupdf import mupdf

    listed = _DIFFERENCES.search(encoding)
    out: dict[int, str] = {}
    code: int | None = None
    for entry in _ENTRY.findall(listed.group(1)) if listed else ():
        if not entry.startswith("/"):
            code = int(entry)
            continue
        if code is None:
            continue
        name = entry[1:]
        if _JOINED.fullmatch(name) and mupdf.fz_unicode_from_glyph_name(name) == ord(name[0]):
            out[code] = name.replace("_", "")
        code += 1
    return out


def _encoding(doc: Any, font: int) -> str:
    kind, value = doc.xref_get_key(font, "Encoding")
    return str(doc.xref_object(int(value.split()[0])) if kind == "xref" else value)


def _mend(doc: Any, font: int) -> bool:
    """Give one font the map it lacks. False when it needs none."""
    if doc.xref_get_key(font, "ToUnicode")[0] != "null":
        return False  # the font says what its glyphs stand for
    if doc.xref_get_key(font, "Encoding")[0] == "null":
        return False
    letters = sorted(joined_letters(_encoding(doc, font)).items())[:CMAP_LINES]
    if not letters:
        return False
    lines = "\n".join(
        f"<{code:02X}> <{''.join(f'{ord(c):04X}' for c in text)}>" for code, text in letters
    )
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, CMAP.format(count=len(letters), lines=lines).encode("ascii"))
    doc.xref_set_key(font, "ToUnicode", f"{xref} 0 R")
    return True


def _is_font(doc: Any, xref: int) -> bool:
    try:
        return bool(doc.xref_get_key(xref, "Type")[1] == "/Font")
    except Exception:  # a damaged object: MuPDF reads the pages that do not need it
        return False


def _fonts_of(doc: Any, page: int) -> set[int]:
    try:
        return {font[0] for font in doc.get_page_fonts(page)}
    except Exception as e:
        log.warning("page_fonts_not_read", file=doc.name, page=page + 1, error=str(e))
        return set()


def mend_fonts(doc: Any, pages: Iterable[int] | None = None) -> int:
    """How many of an open PDF's fonts were given the map they lack. With ``pages`` (0-based) only
    the fonts those pages use are looked at. Never raises: what cannot be read is left as it is,
    so a damaged object costs a document no more than it did."""
    if not doc.is_pdf:
        return 0
    if pages is None:
        fonts = {x for x in range(1, doc.xref_length()) if _is_font(doc, x)}
    else:
        fonts = {x for n in pages if 0 <= n < len(doc) for x in _fonts_of(doc, n)}
    mended = 0
    for font in sorted(fonts - {0}):
        try:
            mended += _mend(doc, font)
        except Exception as e:  # a damaged font must not cost the document its text
            log.warning("font_not_mended", file=doc.name, font=font, error=str(e))
    return mended


def mended_copy(doc: Any) -> bytes | None:
    """The open PDF with its fonts mended, as a file in memory; None when it needs no mending or
    cannot be written out, and is then read from its own file."""
    if not mend_fonts(doc):
        return None
    try:
        return bytes(doc.tobytes())
    except Exception as e:
        log.warning("mended_pdf_not_written", file=doc.name, error=str(e))
        return None


def open_pdf(path: str | Path, pages: Iterable[int] | None = None) -> Any:
    """The PDF at ``path``, open, its joined letters readable (:func:`mend_fonts`)."""
    import pymupdf

    doc = pymupdf.open(str(path))  # type: ignore[no-untyped-call]
    mend_fonts(doc, pages)
    return doc
