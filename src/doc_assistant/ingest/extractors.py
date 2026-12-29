"""Format-specific extractors. Each returns markdown text."""

import codecs
import functools
import itertools
import posixpath
import re
import statistics
import zipfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlsplit

import structlog
from bs4 import BeautifulSoup
from bs4.dammit import EncodingDetector
from bs4.element import NavigableString

from .column_order import read_pages_column_by_column
from .pdf_fonts import mended_copy

log = structlog.get_logger(__name__)

# PyMuPDF4LLM emits a textual placeholder line for every inline image / vector graphic it
# declines to render, e.g. ``**==> picture [29 x 29] intentionally omitted <==**``. These
# carry no value in the chunk text (figures are handled by the Feature-4b sidecar) and
# pollute both retrieval and text-derived enrichment (KI-14). Anchor to the ``==> … <==``
# frame — NOT the word "picture" — so any object type PyMuPDF4LLM frames the same way is
# stripped. Whole line, tolerant of ``*``/``**`` emphasis and leading/trailing horizontal
# whitespace; ``[^\S\n]`` matches spaces/tabs but not newlines, so ``.`` stays on one line.
_IMAGE_PLACEHOLDER_LINE = re.compile(
    r"^[^\S\n]*\*{0,2}[^\S\n]*==>.*?<==[^\S\n]*\*{0,2}[^\S\n]*$",
    re.MULTILINE,
)
# Collapse the blank-line run a removed placeholder leaves behind so paragraph spacing
# stays single. Only applied when a placeholder was actually removed (see below).
_COLLAPSE_BLANK_LINES = re.compile(r"\n{3,}")


def count_image_placeholders(md: str) -> int:
    """Number of PyMuPDF4LLM image-placeholder lines in ``md`` (KI-14)."""
    return len(_IMAGE_PLACEHOLDER_LINE.findall(md))


def strip_image_placeholders(md: str) -> str:
    """Remove PyMuPDF4LLM image / vector-graphic placeholder lines from markdown.

    Deletes any whole line framed by ``==> … <==`` (tolerating ``*``/``**`` emphasis and
    surrounding whitespace), then collapses the blank-line run left behind so paragraph
    spacing stays single.

    A **no-op when no placeholder is present**: text with none is returned byte-for-byte
    unchanged, so unaffected documents keep their content hash and are never needlessly
    re-ingested. The blank-line collapse fires only when a placeholder was removed, so its
    (benign) side effect is confined to documents that are already changing. The transform
    is idempotent — a second pass finds nothing to strip. See KI-14.
    """
    if not _IMAGE_PLACEHOLDER_LINE.search(md):
        return md
    stripped = _IMAGE_PLACEHOLDER_LINE.sub("", md)
    return _COLLAPSE_BLANK_LINES.sub("\n\n", stripped)


# Everything that is markup or scaffolding rather than content, for the "did the markdown keep the
# page?" comparison below: page markers, image placeholders, heading hashes, table pipes, rules.
_PAGE_MARKER = re.compile(r"<!--\s*page:\d+\s*-->")
_NON_CONTENT = re.compile(r"[#*|\-\s]+")

# A page whose markdown retains less than this share of its text layer has been LOST, not merely
# reformatted, and the text layer is used instead.
#
# **Structural, not corpus-tuned.** The two populations do not overlap or even come close
# (measured 2026-08-07, this corpus): 14 healthy PDFs over 28 pages kept **97.3%-108.9%** (ratios
# slightly exceed 1.0 because markdown adds structure the raw text lacks), while the three
# scan-with-text-layer documents kept **0.0%-3.2%**. Any value in that ~94-point gap selects the
# same pages; 0.5 is the middle of it. If a future corpus lands *between* these populations, that
# is a real signal to re-measure, not to nudge the constant.
_TEXT_LAYER_KEPT_MIN = 0.5


def _substantive_len(text: str) -> int:
    """Length of ``text`` ignoring whitespace and pure-markup characters."""
    return len(_NON_CONTENT.sub("", _PAGE_MARKER.sub("", text)))


def _ocr_regions(page: Any, keep_ocr_text: bool) -> tuple[list[Any], list[Any]]:
    """The page's text spans split as PyMuPDF4LLM's OCR step splits them: ``legible`` (drawn,
    no replacement characters) stays as it is; ``replaced`` (replacement characters, and an
    invisible OCR layer unless it is kept) is taken off the page, the new OCR text standing in."""
    import pymupdf

    filled_or_stroked = 16 | 32  # FZ_STEXT_FILLED, FZ_STEXT_STROKED
    legible: list[Any] = []
    replaced: list[Any] = []
    for block in page.get_text("dict", flags=pymupdf.TEXT_ACCURATE_BBOXES)["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                invisible = not span["char_flags"] & filled_or_stroked
                if invisible and keep_ocr_text:
                    legible.append(span["bbox"])
                elif invisible or chr(0xFFFD) in span["text"]:
                    replaced.append(span["bbox"])
                else:
                    legible.append(span["bbox"])
    return legible, replaced


#: A page whose drawn text lies over images for at least this share of its characters is a scan
#: with its text layer drawn over the page image, and OCR must not read that text a second time.
#:
#: **Structural, not corpus-tuned.** Measured 2026-12-10 on the 336 pages (of 4,552, the library
#: and the public PDF set) that carry any drawn text over an image: a scan's pages sit at 1.0 (163
#: of 163), a digital paper's (figure labels, an icon by a name) at 0.61 at most and mostly under
#: 0.1. 0.8 is the middle of that gap; a page between the two is a reason to re-measure. Below it
#: the page is read exactly as PyMuPDF4LLM reads it: masking a figure's labels moved its layout
#: (a paragraph read into the figure, characters doubled) for no gain.
_SCAN_TEXT_OVER_IMAGE_MIN = 0.8


def _scan_text_layer(page: Any) -> list[Any]:
    """The line boxes of a scan's drawn text layer, to paint out before OCR reads the page image:
    the boxes of drawn text over an image, when that text is at least
    ``_SCAN_TEXT_OVER_IMAGE_MIN`` of the page's drawn text; none otherwise. Line boxes, not
    glyph-tight ones, so no sliver of a letter is left for OCR to read."""
    import pymupdf

    mu: Any = pymupdf  # its type stubs leave `Rect` untyped
    images = [mu.Rect(info["bbox"]) for info in page.get_image_info()]
    if not images:
        return []
    boxes: list[Any] = []
    over = total = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                drawn = span["char_flags"] & (16 | 32)  # FZ_STEXT_FILLED, FZ_STEXT_STROKED
                chars = len(span["text"].strip())
                if not drawn or not chars:
                    continue
                total += chars
                box = mu.Rect(span["bbox"])
                if any(box.intersects(image) for image in images):
                    boxes.append(box)
                    over += chars
    if not total or over < _SCAN_TEXT_OVER_IMAGE_MIN * total:
        return []
    return boxes


def _ocr_beside_text_layer(
    page: Any,
    dpi: int = 300,
    pixmap: Any = None,
    language: str = "eng",
    keep_ocr_text: bool = False,
) -> None:
    """PyMuPDF4LLM's OCR callback, its own steps, except that OCR does not read a scan's drawn text
    layer a second time (KI-102).

    The library's step takes the legible text off a copy of the page and OCRs what is left. On a
    scan whose text layer is drawn over the page image the words stay in the image, so OCR read
    every one again and both copies reached the markdown (`This This chapter ...`). Here the copy
    also has white painted over a scan's text layer (:func:`_scan_text_layer`). Any other page is
    read exactly as the library reads it: the same copy, the same image, the same OCR. ``pixmap``
    is part of the callback's signature and unused, as in the library's.
    """
    import pymupdf

    mu: Any = pymupdf  # its type stubs do not list the redaction constants
    legible, replaced = _ocr_regions(page, keep_ocr_text)
    image = None
    if legible:
        scratch = pymupdf.open()  # type: ignore[no-untyped-call]
        scratch.insert_pdf(page.parent, from_page=page.number, to_page=page.number)  # type: ignore[no-untyped-call]
        copy = scratch[0]
        for bbox in legible:
            copy.add_redact_annot(bbox)
        copy.apply_redactions(
            images=mu.PDF_REDACT_IMAGE_NONE,
            graphics=mu.PDF_REDACT_LINE_ART_NONE,
            text=mu.PDF_REDACT_TEXT_REMOVE,
        )
        for box in _scan_text_layer(page):
            copy.draw_rect(box, color=None, fill=(1, 1, 1), overlay=True)
        image = copy.get_pixmap(dpi=dpi)
    if image is None:
        image = page.get_pixmap(dpi=dpi)
    if replaced:
        for bbox in replaced:
            page.add_redact_annot(bbox)
        page.apply_redactions(
            images=mu.PDF_REDACT_IMAGE_NONE,
            graphics=mu.PDF_REDACT_LINE_ART_NONE,
            text=mu.PDF_REDACT_TEXT_REMOVE,
        )
    ocr = pymupdf.open("pdf", image.pdfocr_tobytes(language=language))  # type: ignore[no-untyped-call]
    layer = ocr[0]
    layer.add_redact_annot(layer.rect)
    layer.apply_redactions(
        images=mu.PDF_REDACT_IMAGE_REMOVE,
        graphics=mu.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
        text=mu.PDF_REDACT_TEXT_NONE,
    )
    page.show_pdf_page(page.rect, ocr, 0)


@functools.cache
def tesseract_data() -> str | None:
    """Tesseract's language folder, or None when Tesseract is not installed. Looked up once per
    process: each lookup starts two shell commands.

    ``pymupdf.get_tessdata`` never returns None: without Tesseract it raises ``RuntimeError``.
    Testing it for None failed every PDF on a machine without Tesseract (0.8.1's clean-machine run,
    2026-12-10), and only there: the build box has Tesseract and the unit test faked the call.
    """
    import pymupdf

    try:
        found: str | None = pymupdf.get_tessdata()  # type: ignore[no-untyped-call]
    except RuntimeError:
        return None
    return found or None


def _ocr_options() -> dict[str, Any]:
    """The OCR arguments for ``pymupdf4llm.to_markdown``: :func:`_ocr_beside_text_layer` when
    Tesseract is installed; nothing otherwise, so a machine without it reads as before (no OCR,
    and PyMuPDF4LLM's other page handling unchanged)."""
    if tesseract_data() is None:
        return {}
    return {"ocr_function": _ocr_beside_text_layer}


def extract_pdf_pymupdf(
    pdf_path: Path,
    keep_spaced: frozenset[str] = frozenset(),
    spacing: Mapping[str, str] | None = None,
    record: list[dict[str, Any]] | None = None,
) -> str:
    """PDF extraction with page markers preserved as HTML comments.

    **Closes letter-spacing the page does not show** (ADR-056): each page's markdown goes through
    :func:`apply_letter_spacing` with the runs :func:`letter_spacing_page_runs` reads from that
    page's glyphs. ``keep_spaced`` and ``spacing`` are the document's ignore-list entries: runs
    left as extracted, and runs spaced the user's way. Every run found is appended to ``record``
    (ADR-056 point 7) with its page and what was written, so the app can show what was done to
    this document's text; the counts are logged per document.

    **Falls back to the page's text layer when the markdown conversion loses it.** A scanned page
    that carries an invisible OCR text layer behind a full-page image is rendered by PyMuPDF4LLM as
    a *picture placeholder* — the text never reaches the markdown — and `strip_image_placeholders`
    (KI-14) then removes even that, leaving a heading marker or nothing at all. The document
    survives ingest with a handful of empty chunks and becomes silently unretrievable.

    Measured on this corpus (2026-08-07): three documents lost **97-100%** of their text this way —
    `hubel_wiesel_1959` kept 86 characters of 45,995, `hodgkin_huxley_1952` 3,219 of 88,754,
    `hebb_1949` 5,117 of 776,162 — and together they accounted for **6 of the 7** retrieval misses
    on the private eval set. Their text layers are good (88-94% word-like across sampled pages);
    nothing needed OCR, the extractor was simply discarding what was already there.

    The fallback stays **inside this one extraction path** — the same principle that decided
    ADR-039 — so a recovered page flows onward through page markers, chunking, table splicing and
    the health scorer exactly like any other. It cannot fire on a healthy page: see
    ``_TEXT_LAYER_KEPT_MIN``.
    """
    import pymupdf
    import pymupdf4llm

    _keep_ligature_letters_in_table_cells()
    read_pages_column_by_column()
    doc = pymupdf.open(str(pdf_path))  # type: ignore[no-untyped-call]
    # Two letters printed as one glyph (KI-118). A PDF that has some is read from a mended copy in
    # memory; any other from its file, as always.
    mended = mended_copy(doc)
    parts: list[str] = []
    found: list[dict[str, Any]] = []
    ocr = _ocr_options()
    for page_num in range(len(doc)):
        # Mark the start of each page so chunks can be tagged
        parts.append(f"\n<!-- page:{page_num + 1} -->\n")
        # Opened again for each page: OCR draws on the page it reads.
        source: Any = str(pdf_path) if mended is None else pymupdf.open("pdf", mended)  # type: ignore[no-untyped-call]
        page_md = pymupdf4llm.to_markdown(source, pages=[page_num], **ocr)
        page_md = _recover_lost_page(doc, page_num, page_md)
        try:
            runs = letter_spacing_page_runs(doc[page_num])
        except Exception as e:
            # A repair that fails the document would be worse than the spacing it repairs.
            log.warning(
                "letter_spacing_page_skipped",
                file=pdf_path.name,
                page=page_num + 1,
                error=str(e),
            )
            runs = []
        page_md, outcomes = apply_letter_spacing(page_md, runs, keep_spaced, spacing or {})
        found.extend({**run, "page": page_num + 1} for run in outcomes)
        parts.append(page_md)
    doc.close()  # type: ignore[no-untyped-call]
    if record is not None:
        record.extend(found)
    if found or keep_spaced or spacing:
        states = [run["state"] for run in found if run["in_text"]]
        log.info(
            "letter_spacing_closed",
            file=pdf_path.name,
            closed=states.count("closed"),
            kept=states.count("kept"),
            yours=states.count("yours"),
            maths_left=states.count("maths"),
            ignore_entries=len(keep_spaced) + len(spacing or {}),
        )
    return "\n".join(parts)


# KI-64. Importing pymupdf4llm turns PyMuPDF's quad corrections off for the whole process, and with
# them off the second letter of a ligature PyMuPDF splits back into letters ("fi" -> "f", "i") gets
# a box of zero width. Both table-cell functions keep a character only if more than half of its
# box lies inside the cell, and zero is never more than half of zero, so "fine-tuning" became
# "fne-tuning" in every table cell of 19 of 104 documents. Prose is not filtered by box and kept
# the letter. Width in points of the box a zero-width character is given at its own origin: enough
# to exist, far too little to reach a neighbouring cell. Structural, not tuned.
_HAIR = 0.01


def widen_zero_width_chars(blocks: Iterable[dict[str, Any]]) -> None:
    """Give every character of zero width a box a hair wide at its origin, in place (KI-64).

    ``blocks`` are PyMuPDF ``rawdict`` text blocks. A character whose box already has width is left
    as it is, so a second pass changes nothing; a block without characters (an OCR page's ``dict``
    blocks) is passed over."""
    for block in blocks:
        for line in block.get("lines", ()):
            for span in line.get("spans", ()):
                for char in span.get("chars", ()):
                    x0, y0, x1, y1 = char["bbox"]
                    if x1 <= x0:
                        x = char["origin"][0]
                        char["bbox"] = (x, y0, x + _HAIR, y1)


class _WidenedTextPage:
    """A PyMuPDF text page whose ``rawdict`` gives zero-width characters a box (KI-64)."""

    def __init__(self, textpage: Any) -> None:
        self._textpage = textpage

    def extractRAWDICT(self, *args: Any, **kwargs: Any) -> Any:  # PyMuPDF's name
        raw = self._textpage.extractRAWDICT(*args, **kwargs)
        widen_zero_width_chars(raw["blocks"])
        return raw


class _CellTextOfTextPage:
    """``pymupdf.table.extract_cells`` reading a widened text page: the cell text pymupdf4llm takes
    when its layout module is not installed (KI-64)."""

    def __init__(self, original: Callable[..., str]) -> None:
        self.original = original

    def __call__(self, textpage: Any, cell: Any, markdown: bool = False) -> str:
        return self.original(_WidenedTextPage(textpage), cell, markdown=markdown)


class _CellTextOfBlocks:
    """``pymupdf4llm.helpers.utils.extract_cells`` on widened blocks: the cell text of
    pymupdf4llm's layout path, the one this app runs (KI-64)."""

    def __init__(self, original: Callable[..., str]) -> None:
        self.original = original

    def __call__(
        self, table_blocks: Any, cell: Any, markdown: bool = False, ocrpage: bool = False
    ) -> str:
        widen_zero_width_chars(table_blocks)
        return self.original(table_blocks, cell, markdown=markdown, ocrpage=ocrpage)


def _keep_ligature_letters_in_table_cells() -> None:
    """Wrap both table-cell functions so a ligature's second letter is kept (KI-64). Idempotent.

    Neither library's code is copied or edited: each function is handed characters whose boxes it
    can measure. Called from :func:`extract_pdf_pymupdf`, so it is part of the PDF extraction
    fingerprint, and changing it re-extracts every cached PDF (KI-40). If an upgrade moves either
    function, nothing is wrapped and the miss is logged rather than raised;
    ``test_the_table_cell_functions_keep_their_shape`` fails first."""
    import pymupdf.table
    from pymupdf4llm.helpers import utils

    for module, wrapper in ((pymupdf.table, _CellTextOfTextPage), (utils, _CellTextOfBlocks)):
        original = getattr(module, "extract_cells", None)
        if original is None:
            log.warning("ki64_cell_text_not_wrapped", module=module.__name__)
        elif not isinstance(original, wrapper):
            setattr(module, "extract_cells", wrapper(original))  # noqa: B010 - an untyped module


class _TextPage(Protocol):
    def get_text(self) -> str: ...


class _PagedDoc(Protocol):
    """Just enough of a PyMuPDF ``Document`` to read a page's text layer.

    Structural, so the real ``pymupdf.Document`` satisfies it without an import and a stub can too
    — which is what lets the recovery be tested without a PDF fixture.
    """

    def __getitem__(self, index: int, /) -> _TextPage: ...


def _recover_lost_page(doc: _PagedDoc, page_num: int, page_md: str) -> str:
    """Return ``page_md``, or the page's raw text layer when the markdown lost it.

    Kept separate from :func:`extract_pdf_pymupdf` so it is testable without a real PDF, and so the
    "is this page lost?" judgement has one home. Any failure to read the text layer returns the
    markdown unchanged — a recovery that raises would be worse than the gap it fixes.
    """
    try:
        raw = doc[page_num].get_text().strip()  # type: ignore[index]
    except Exception:
        return page_md
    raw_len = _substantive_len(raw)
    if raw_len == 0:
        return page_md  # genuinely no text layer (a true scan) — OCR territory, not this
    if _substantive_len(page_md) >= _TEXT_LAYER_KEPT_MIN * raw_len:
        return page_md
    return raw


# ADR-056. PyMuPDF writes a space wherever two glyphs are drawn apart and marks each one it
# writes (`char["synthetic"]`), so a title set with letter-spacing comes out as "N E U R O N S".
# These close the spaces the page does not show, from evidence in the PDF only. Each constant is
# a property of type, not of this library (all measured in em of the smaller glyph):
#   _HALF_SPACE_EM — half a quarter-em word space: a word break in tracked text is the tracking
#                    plus a space, a letter gap the tracking alone, and this sits between them;
#   _TOUCH_EM      — glyphs closer than this touch; no face sets a word space that narrow;
#   _BASELINE_EM   — a sub- or superscript sits well off its line; one line of letters does not.
_HALF_SPACE_EM = 0.125
_TOUCH_EM = 0.05
_BASELINE_EM = 0.1
#: Marks that may close a letter-spaced word ("NEURONS:"). A string, not a set: the extraction
#: fingerprint hashes this value's repr, and a set's repr order changes between processes.
_CLOSING_MARKS = ":;,.!?\u2019"
#: An ignore-list entry that keeps every run of a document spaced (ADR-056).
KEEP_ALL_SPACED = "*"
#: A page one image covers at least this much of is a scan, and its text an OCR layer whose glyph
#: positions are estimates, so the rule leaves it alone. Structural: measured 2026-10-24 on 3,341
#: pages, scans sit at 0.9 and above, every other page at 0.7 or below, and no page between; this
#: is the middle of that gap, as `_TEXT_LAYER_KEPT_MIN` sits in its own.
_SCANNED_PAGE_MIN = 0.8
#: Layout boxes (pymupdf4llm's own analysis) whose content is not running text: the rule leaves
#: them alone, however their glyphs are spaced.
_NOT_TEXT_BOXES = ("formula", "picture", "table")
#: Glyphs that make a run of touching glyphs maths rather than a word: it stays as extracted.
#: Not "/", "-", "." or ":", which URLs are made of.
_MATH_GLYPHS = "=+\u2212\u00d7\u00b7\u2219<>\u2264\u2265\u00b1\u2211\u222b\u221a\u2217^"
#: A URL or a piece of one cut at a line end: a scheme, ``www.``, or a domain before a path.
_URL_SHAPE = re.compile(r"://|\bwww\.|[a-z0-9]\.[a-z]{2,}/", re.IGNORECASE)
#: What may sit directly before a run in the markdown: a space, or the emphasis pymupdf4llm wraps
#: around bold, italic, monospaced or struck-out text. Anything else is another word's tail.
_RUN_START = r"(?<![^\s*_`~])"

#: A join, as ``(spaced, joined, kind)``: the run as PyMuPDF reads it with one space between
#: glyphs, the run as the page shows it, and its kind: ``"tracked"`` (letters drawn apart),
#: ``"invisible"`` (space glyphs between touching glyphs), ``"url"`` (an invisible run in a URL),
#: or ``"maths"`` (an invisible run of maths, whose joined form is its spaced form: left alone).
SpacingJoin = tuple[str, str, str]
#: One token of a line: its glyphs, and the spaces that follow them (``rawdict`` characters).
_GlyphToken = tuple[list[dict[str, Any]], list[dict[str, Any]]]


def _glyph_tokens(chars: list[dict[str, Any]]) -> list[_GlyphToken]:
    """A line's glyphs split at spaces: ``[(glyphs, the spaces that follow them)]``."""
    tokens: list[_GlyphToken] = []
    for ch in chars:
        if ch["c"].isspace():
            if tokens:
                tokens[-1][1].append(ch)
        elif not tokens or tokens[-1][1]:
            tokens.append(([ch], []))
        else:
            tokens[-1][0].append(ch)
    return tokens


def letter_spacing_joins(line: Mapping[str, Any]) -> list[SpacingJoin]:
    """The letter-spaced runs in one PyMuPDF ``rawdict`` text line, and how each closes (ADR-056).

    A run is three or more one-glyph tokens in a row with at least three letters. It closes as
    **tracked** text when its letter gaps are spaces PyMuPDF added, it is all letters (a closing
    mark may follow a letter), its glyphs share a baseline, its spacing is narrower than its
    letters, and its neighbours on the line sit at a word break: further than its spacing plus
    half a word space, or behind a space the PDF itself holds. Gaps up to its spacing plus half a
    word space close; wider ones stay one space. Failing that, any gap in the run under
    ``_TOUCH_EM`` closes as **invisible**: a space glyph between glyphs that touch.

    An invisible run in a URL (one that holds a URL shape, or follows one on its line) is a
    **url**; one holding a maths glyph and no URL is **maths**, and stays as extracted.

    What stays, on purpose: a space glyph the reader can see (``a r t i c l e``), an OCR layer's
    word fragments (their neighbours sit as close as their letters), maths, sub- and superscripts.
    A spaced word in a PDF that holds no space glyphs at all also stays: geometry cannot tell it
    from one-letter words."""
    return [join for join, _ in _line_runs(line)]


def _line_runs(line: Mapping[str, Any]) -> list[tuple[SpacingJoin, tuple[float, ...]]]:
    """:func:`letter_spacing_joins`, each with the box around its glyphs."""
    chars = [{**c, "size": s["size"]} for s in line.get("spans", ()) for c in s.get("chars", ())]
    dx, dy = line.get("dir", (1.0, 0.0))

    def extent(c: Mapping[str, Any]) -> tuple[float, float]:
        x0, y0, x1, y1 = c["bbox"]
        a, b = x0 * dx + y0 * dy, x1 * dx + y1 * dy
        return min(a, b), max(a, b)

    def gap(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
        return (extent(b)[0] - extent(a)[1]) / (min(a["size"], b["size"]) or 1.0)

    tokens = _glyph_tokens(chars)
    runs: list[tuple[SpacingJoin, tuple[float, ...]]] = []
    i = 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and len(tokens[j][0]) == 1:
            j += 1
        if j - i >= 3:
            join = _close_run(tokens, i, j, gap, extent, (dx, dy))
            if join is not None:
                boxes = [tok[0][0]["bbox"] for tok in tokens[i:j]]
                box = (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                )
                runs.append((join, box))
        i = max(j, i + 1)
    return runs


def _close_run(
    tokens: list[_GlyphToken],
    i: int,
    j: int,
    gap: Callable[[Mapping[str, Any], Mapping[str, Any]], float],
    extent: Callable[[Mapping[str, Any]], tuple[float, float]],
    direction: tuple[float, float],
) -> SpacingJoin | None:
    """How the run ``tokens[i:j]`` of one-glyph tokens closes, or ``None`` (rules: the caller)."""
    run = tokens[i:j]
    glyphs = [t[0][0] for t in run]
    if sum(c["c"].isalpha() for c in glyphs) < 3:
        return None
    gaps = [gap(a, b) for a, b in itertools.pairwise(glyphs)]
    letter_gaps = [
        gaps[k]
        for k in range(len(gaps))
        if run[k][1]
        and all(s["synthetic"] for s in run[k][1])
        and glyphs[k]["c"].isalpha()
        and glyphs[k + 1]["c"].isalpha()
    ]
    wordlike = all(
        c["c"].isalpha() or (k > 0 and c["c"] in _CLOSING_MARKS and glyphs[k - 1]["c"].isalpha())
        for k, c in enumerate(glyphs)
    )
    dx, dy = direction
    across = [c["origin"][0] * -dy + c["origin"][1] * dx for c in glyphs]
    one_baseline = max(across) - min(across) <= _BASELINE_EM * min(c["size"] for c in glyphs)

    close: list[bool] = []
    kind = "tracked"
    if len(letter_gaps) >= 2 and wordlike and one_baseline:
        t = statistics.median(letter_gaps)
        widths = sorted(
            (extent(c)[1] - extent(c)[0]) / (c["size"] or 1.0) for c in glyphs if c["c"].isalpha()
        )

        def word_break(spaces: list[dict[str, Any]], g: float) -> bool:
            return g > t + _HALF_SPACE_EM or any(not s["synthetic"] for s in spaces)

        edges = t < widths[len(widths) // 2]
        if i > 0:
            edges = edges and word_break(tokens[i - 1][1], gap(tokens[i - 1][0][-1], glyphs[0]))
        if j < len(tokens):
            edges = edges and word_break(run[-1][1], gap(glyphs[-1], tokens[j][0][0]))
        if edges:
            close = [g <= t + _HALF_SPACE_EM for g in gaps]
    if not any(close):
        kind = "invisible"
        close = [g < _TOUCH_EM for g in gaps]
    if not any(close):
        return None
    spaced = " ".join(c["c"] for c in glyphs)
    joined = glyphs[0]["c"] + "".join(
        ("" if shut else " ") + c["c"] for shut, c in zip(close, glyphs[1:], strict=True)
    )
    if kind == "invisible":
        before = "".join(c["c"] for c in tokens[i - 1][0]) if i > 0 else ""
        if _URL_SHAPE.search(joined) or _URL_SHAPE.search(before):
            kind = "url"
        elif any(c["c"] in _MATH_GLYPHS for c in glyphs):
            return spaced, spaced, "maths"
    return spaced, joined, kind


def letter_spacing_page_joins(page: Any) -> list[SpacingJoin]:
    """Every join on one PyMuPDF page, as ``(spaced, joined, kind)``: the runs of
    :func:`letter_spacing_page_runs` without their boxes."""
    return [(r["spaced"], r["joined"], r["kind"]) for r in letter_spacing_page_runs(page)]


def letter_spacing_page_runs(page: Any) -> list[dict[str, Any]]:
    """Every letter-spaced run on one PyMuPDF page, read with pymupdf4llm's layout-path flags.

    Each run is ``spaced``, ``joined`` and ``kind`` (see ``SpacingJoin``), its ``box`` on the page
    (x0, y0, x1, y1 in points), and the ``label`` of the layout box it sits in ("page-header",
    "text", ...; "" when it sits in none). None on a scanned page (``_SCANNED_PAGE_MIN``), and none
    inside a formula, picture or table box. The layout is only analysed on a page that has a run
    to check: it is the costly part of extraction, and few pages need it."""
    import pymupdf
    import pymupdf4llm  # noqa: F401  # activates the layout analysis extraction itself runs

    if _scanned_page(page):
        return []
    flags = (
        pymupdf.TEXT_COLLECT_STYLES
        | pymupdf.TEXT_COLLECT_VECTORS
        | pymupdf.TEXT_PRESERVE_IMAGES
        | pymupdf.TEXT_ACCURATE_BBOXES
        | pymupdf.TEXT_MEDIABOX_CLIP
        | pymupdf.TEXT_IGNORE_ACTUALTEXT
    )
    blocks = page.get_textpage(flags=flags).extractRAWDICT()["blocks"]
    runs = [run for b in blocks for line in b.get("lines", ()) for run in _line_runs(line)]
    if not runs:
        return []
    page.get_layout()
    rect = type(page.rect)  # PyMuPDF's Rect, reached through the page: it is untyped
    layout = [(rect(b[:4]), str(b[4])) for b in (page.layout_information or ())]
    skip = [box for box, label in layout if label in _NOT_TEXT_BOXES]
    found: list[dict[str, Any]] = []
    for (spaced, joined, kind), box in runs:
        where = rect(box)
        if _mostly_inside(where, skip):
            continue
        label = next((lab for b, lab in layout if _mostly_inside(where, [b])), "")
        found.append(
            {"spaced": spaced, "joined": joined, "kind": kind, "box": list(box), "label": label}
        )
    return found


def _scanned_page(page: Any) -> bool:
    """Whether one image covers at least ``_SCANNED_PAGE_MIN`` of the page."""
    area = page.rect.get_area() or 1.0
    return any(
        (type(page.rect)(info["bbox"]) & page.rect).get_area() / area >= _SCANNED_PAGE_MIN
        for info in page.get_image_info()
    )


def _mostly_inside(box: Any, boxes: Iterable[Any]) -> bool:
    """Whether more than half of ``box`` lies inside one of ``boxes`` (PyMuPDF rects)."""
    area = box.get_area()
    return area > 0 and any((box & other).get_area() > area / 2 for other in boxes)


def close_letter_spacing(
    page_md: str, joins: Iterable[SpacingJoin], keep_spaced: frozenset[str] = frozenset()
) -> tuple[str, list[SpacingJoin]]:
    """``page_md`` with each join's spaced form replaced by its joined form, and the joins applied.

    :func:`apply_letter_spacing` for bare joins, reporting only those it closed. A join whose
    spaced form is in ``keep_spaced`` (the ignore list, ADR-056) is left as it is, and so is every
    join when ``keep_spaced`` holds ``KEEP_ALL_SPACED``, and every ``"maths"`` run."""
    runs = [{"spaced": s, "joined": j, "kind": k} for s, j, k in joins]
    page_md, outcomes = apply_letter_spacing(page_md, runs, keep_spaced, {})
    return page_md, [
        (r["spaced"], r["joined"], r["kind"])
        for r in outcomes
        if r["state"] == "closed" and r["in_text"]
    ]


def user_spacing_is_valid(spaced: str, chosen: str) -> bool:
    """Whether ``chosen`` respaces ``spaced`` and changes nothing else (ADR-056 point 10).

    The same glyphs in the same order, single spaces only, none at either end: an entry that
    would change a letter is not a spacing, and the extractor never applies it."""
    return (
        bool(chosen)
        and chosen == chosen.strip(" ")
        and "  " not in chosen
        and chosen.replace(" ", "") == spaced.replace(" ", "")
    )


def apply_letter_spacing(
    page_md: str,
    runs: Iterable[Mapping[str, Any]],
    keep_spaced: frozenset[str] = frozenset(),
    spacing: Mapping[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """``page_md`` with each run written as decided, and every run with what became of it.

    Text only, so it can be tested without a PDF. A run's spaced form is matched with one to
    three spaces between glyphs, as markdown writes it, once per run, inside any emphasis the
    markdown wraps around it (``**N E U**``; the emphasis stays). Each run comes back with a
    ``state`` (``closed`` by the rule, ``kept`` by the ignore list or ``KEEP_ALL_SPACED``,
    ``yours`` when the user's spacing was applied, ``maths`` left alone by the rule), the text
    now ``written`` there, and ``in_text``: False when the run never reached this markdown (a
    margin label the layout path drops). User spacing that fails :func:`user_spacing_is_valid`
    is logged and the rule decides instead. Only spaces are ever added or removed."""
    spacing = spacing or {}
    outcomes: list[dict[str, Any]] = []
    for run in runs:
        spaced, joined, kind = run["spaced"], run["joined"], run["kind"]
        chosen = spacing.get(spaced)
        if chosen is not None and not user_spacing_is_valid(spaced, chosen):
            log.warning("letter_spacing_entry_rejected", run=spaced, spacing=chosen)
            chosen = None
        if KEEP_ALL_SPACED in keep_spaced or spaced in keep_spaced:
            state, write = "kept", spaced
        elif chosen is not None:
            state, write = "yours", chosen
        elif kind == "maths":
            state, write = "maths", spaced
        else:
            state, write = "closed", joined
        pattern = re.compile(
            _RUN_START
            + r"[ \t]{1,3}".join(re.escape(g) for g in spaced.split(" "))
            + r"(?![^\W_])"
        )
        match = pattern.search(page_md)
        if match is not None and state in ("closed", "yours"):
            # Sliced in rather than `sub`bed: a replacement string reads a backslash as an escape,
            # and OCR noise can hold one.
            page_md = page_md[: match.start()] + write + page_md[match.end() :]
        elif match is not None:
            write = match.group(0)  # a word break in a spaced run can be wider than one space
        outcomes.append({**run, "state": state, "written": write, "in_text": match is not None})
    return page_md, outcomes


# Page furniture rather than content. `head` matters as much as the rest: `get_text()` reaches it,
# so a page `<title>` otherwise lands above the real `<h1>` as a bare line that nothing downstream
# can distinguish from an opening sentence.
_NON_CONTENT_TAGS = ("head", "script", "style", "nav", "footer")

# Inline elements — their boundaries sit *inside* a sentence. `get_text(separator="\n")` emits a
# newline at every tag boundary, so `must not <strong>split</strong> it` arrives as three lines;
# unwrapping them first removes the boundary rather than trying to repair the text afterwards.
# The separator itself has to stay `\n`: it is what keeps `<p>`, `<li>` and headings apart.
_INLINE_TAGS = (
    "a", "abbr", "b", "cite", "code", "em", "i", "mark",
    "q", "s", "small", "span", "strong", "sub", "sup", "u",
)  # fmt: skip


# Landmarks that are a site's furniture wherever they sit (WAI-ARIA roles: menus, the search box,
# the site header, the site footer).
_FURNITURE_ROLES = ("navigation", "search", "banner", "contentinfo")
# DPUB-ARIA roles of a note or a list of notes: content, even in an ``aside`` or outside ``main``.
_NOTE_ROLES = frozenset({"doc-footnote", "doc-endnote", "doc-endnotes", "doc-footnotes", "note"})


def _is_note(tag: Any) -> bool:
    return bool(_NOTE_ROLES.intersection(str(tag.get("role") or "").split()))


def _html_table_rows(table: Any) -> list[list[str]]:
    """A table's rows as cell text, a spanned cell followed by empty cells for the columns it
    spans. Rows of a nested table belong to that table, not this one."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        row: list[str] = []
        for cell in tr.find_all(["td", "th"], recursive=False):
            row.append(" ".join(cell.get_text(" ").split()))
            span = str(cell.get("colspan") or "1")
            row.extend([""] * (min(int(span), _ODT_MAX_REPEAT) - 1 if span.isdigit() else 0))
        if any(row):
            rows.append(row)
    return rows


def _math_to_tex(math: Any) -> None:
    """A MathML formula once, as its TeX: ``$…$`` inline, ``$$…$$`` on its own line for display
    math. MathML carries the formula twice, its presentation tokens and a TeX annotation, and
    ``get_text`` read both (``20`` came out ``20 20``). The TeX is the ``alttext`` attribute or
    the ``application/x-tex`` annotation; without either, the presentation text alone."""
    tex = str(math.get("alttext") or "").strip()
    if not tex:
        annotation = math.find("annotation", attrs={"encoding": "application/x-tex"})
        tex = annotation.get_text().strip() if annotation is not None else ""
    if not tex:
        for extra in math.find_all(["annotation", "annotation-xml"]):
            extra.decompose()
        math.replace_with(" ".join(math.get_text(" ").split()))
        return
    tex = " ".join(tex.split())
    math.replace_with(f"\n$${tex}$$\n" if math.get("display") == "block" else f"${tex}$")


def _is_equation_layout(table: Any) -> bool:
    """A table that lays out an equation over lines (a converter's aligned equations): no header
    cell, and math in most of its cells. A data table has a header or holds mostly text; on the
    format set the two kinds never met on both signs (19 layouts, 33 data tables)."""
    if table.find(["th", "thead"]):
        return False
    cells = [
        c for tr in table.find_all("tr") if tr.find_parent("table") is table
        for c in tr.find_all(["td", "th"], recursive=False) if c.get_text(strip=True)
    ]  # fmt: skip
    return 2 * sum(1 for c in cells if c.find("math")) > len(cells)


#: A line that opens with one to six ``#`` and a space: a markdown heading, and the line the
#: passage splitter cuts a section on (``chunking.HEADING_MARKER``). A reader that writes its own
#: headings (every one but Markdown's and the PDF reader's, whose page text is markdown already)
#: finds such a line in the document's text only as text: an R or shell comment in a script, a
#: numbered tag. Escaped as ``\#`` so it stays text; the cost is the backslash in a passage shown
#: plainly (0.8.1 ingestion plan, decision 3).
_BODY_HASH_LINE = re.compile(r"^([ \t]*)(#{1,6})(?=\s)", re.MULTILINE)


def _escape_body_hashes(text: str) -> str:
    """``text`` with the ``#`` mark that opens any of its lines escaped (``_BODY_HASH_LINE``)."""
    return _BODY_HASH_LINE.sub(r"\1\\\2", text)


def _soup_to_markdown(
    soup: BeautifulSoup, fmt: str = "html", tables: list[int] | None = None
) -> str:
    """Reduce parsed HTML to markdown-ish text. Shared by the EPUB and HTML extractors.

    One function on purpose. These two extractors held the same rule twice and had already drifted
    apart — HTML dropped page chrome and EPUB did not — which is the shape of the ADR-013 display
    bug (2026-08-19): a rule written twice is a rule that disagrees with itself.

    Order matters. Chrome goes first so its text can never reach the output: the non-content
    tags, the furniture landmarks, hidden elements and every ``aside`` that is not a note. A table
    that reads as a grid (``_is_docx_grid``) becomes a framed markdown table, numbered on
    ``tables`` (the EPUB reader counts across its documents). Headings are converted while they
    are still elements, their text on one line; inline tags are unwrapped and the tree smoothed
    **last**, so the adjacent text nodes an unwrap leaves behind are merged into one before
    ``get_text`` sees them. Without ``smooth()`` the newline simply moves from the tag boundary
    to the string boundary.
    """
    for tag in soup(list(_NON_CONTENT_TAGS)):
        tag.decompose()
    for tag in soup.find_all(attrs={"role": True}):
        if not tag.decomposed and set(str(tag.get("role")).split()) & set(_FURNITURE_ROLES):
            tag.decompose()
    for tag in soup.find_all(True, attrs={"hidden": True}):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all("aside"):
        if not tag.decomposed and not _is_note(tag) and not tag.find(_is_note):
            tag.decompose()
    layouts = [t for t in soup.find_all("table") if _is_equation_layout(t)]  # before the TeX swap
    for math in soup.find_all("math"):
        _math_to_tex(math)
    counter = tables if tables is not None else [0]
    for table in soup.find_all("table"):
        if table.decomposed or table.find("table") or "presentation" in str(table.get("role")):
            continue
        if any(table is t for t in layouts):
            continue
        rows = _html_table_rows(table)
        if not rows or not _is_docx_grid(rows):
            continue
        counter[0] += 1
        caption = table.find("caption")
        lead = " ".join(caption.get_text(" ").split()) + "\n" if caption else ""
        table.replace_with(f"\n{lead}{_table_block(rows, counter[0], fmt)}\n")
    # Before the headings are written, so their own marks are never escaped. Every text node is
    # escaped, not only those that open a line: a node can come to open one once the inline tags
    # around it are unwrapped, and a mid-line backslash costs less than a false heading.
    for string in soup.find_all(string=True):
        if type(string) is NavigableString:
            escaped = _escape_body_hashes(str(string))
            if escaped != string:
                string.replace_with(escaped)
    for level in range(1, 7):
        for tag in soup.find_all(f"h{level}"):
            for br in tag.find_all("br"):
                br.replace_with(" ")
            text = " ".join(tag.get_text().split())
            tag.replace_with(f"\n{'#' * level} {text}\n" if text else "\n")
    for name in _INLINE_TAGS:
        for tag in soup.find_all(name):
            tag.unwrap()
    soup.smooth()
    return str(soup.get_text(separator="\n").strip())


#: A block is a book's contents page when it holds at least this many links into the book and most
#: of its words are link text. Structural, not tuned: one or two links are a cross-reference
#: (*see Chapter 2 and Chapter 5*) or a back-link (*Return to Figure 4.11*); a contents page
#: lists several places. On the format set's six books, 2 and 3 find the same five blocks (one per
#: book that prints a contents page) and nothing else.
CONTENTS_MIN_LINKS = 3


def _links_into_the_book(href: str, here: str, documents: set[str]) -> bool:
    """``href``, read in the book document named ``here``, points into the book: a fragment of the
    same document or a document of the book's manifest. A web address does not."""
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return False
    if not parts.path:
        return True
    target = posixpath.normpath(posixpath.join(posixpath.dirname(here), unquote(parts.path)))
    return target in documents


def _drop_contents_pages(soup: BeautifulSoup, here: str, documents: set[str]) -> int:
    """Take out of ``soup`` each outermost block that is a contents page written into the book's
    text (a Gutenberg contents table, a Pressbooks contents document): at least
    ``CONTENTS_MIN_LINKS`` links into the book, and more than half its words link text. The
    generated navigation document is skipped by type already; this is the contents page a book
    prints as a chapter. Returns how many blocks went. The file is not changed (ADR-043): the
    page stays in the book, it is only not read as body text."""
    found: list[Any] = []

    def walk(element: Any) -> None:
        if not getattr(element, "name", None):
            return
        if element.name not in ("html", "body"):
            links = [
                a
                for a in element.find_all("a", href=True)
                if _links_into_the_book(str(a["href"]), here, documents)
            ]
            if len(links) >= CONTENTS_MIN_LINKS:
                words = len(element.get_text(" ").split())
                linked = sum(len(a.get_text(" ").split()) for a in links)
                if words and 2 * linked > words:
                    found.append(element)
                    return
        for child in list(element.children):
            walk(child)

    walk(soup.body or soup)
    for element in found:
        element.decompose()
    return len(found)


#: How a chapter is parsed. ebooklib hands each one over rewritten as well-formed XML (entities
#: resolved, open tags closed), so XML it is: read as HTML, a prefixed formula (``m:math``) is not
#: known for one and falls apart into a line per symbol. A constant, not a literal in the call: the
#: extraction fingerprint reads a constant's value, and would not see a literal change.
_EPUB_PARSER = "xml"


def extract_epub(epub_path: Path) -> str:
    """Extract EPUB to markdown: the documents of its spine in reading order, each through
    ``_soup_to_markdown``, its contents pages left out (``_drop_contents_pages``). The book's
    title opens the text unless a heading already says it."""
    from ebooklib import ITEM_DOCUMENT, epub

    book = epub.read_epub(str(epub_path))
    parts: list[str] = []
    tables = [0]

    documents = {item.get_id(): item for item in book.get_items_of_type(ITEM_DOCUMENT)}
    names = {item.get_name() for item in documents.values()}
    spine = [documents[idref] for idref, _ in book.spine if idref in documents]
    # A document the spine leaves out is still read, after it: the manifest is all the book has.
    spine += [item for item in documents.values() if item not in spine]
    for item in spine:
        # The generated navigation document is a manifest item like any other, so this loop would
        # otherwise emit the book's own table of contents as body prose.
        if isinstance(item, epub.EpubNav):
            continue
        soup = BeautifulSoup(item.get_content(), _EPUB_PARSER)
        _drop_contents_pages(soup, item.get_name(), names)
        text = _soup_to_markdown(soup, "epub", tables)
        if text:
            parts.append(text)

    title = book.get_metadata("DC", "title")
    if title:
        name = " ".join(str(title[0][0]).split())
        said = re.compile(r"(?im)^#{1,6} +" + re.escape(name) + r"\s*$")
        if not any(said.search(p) for p in parts):
            parts.insert(0, f"# {name}\n")
    return "\n\n".join(parts)


def _html_main(soup: BeautifulSoup) -> BeautifulSoup:
    """The page's own content, when it marks it: its one ``main`` (or ``role="main"``), else its
    one outermost ``article``, provided it holds most of the page's words (a page that marks a
    small ``main`` is read whole). An ``h1`` outside it comes along with its block (a title and
    date set in a header above ``main``), and so do notes outside it. Otherwise the whole page."""
    body = soup.body or soup
    total = len(body.get_text(" ").split())
    mains: list[Any] = list(soup.find_all("main") or soup.find_all(attrs={"role": "main"}))
    if len(mains) != 1:
        mains = [a for a in soup.find_all("article") if a.find_parent("article") is None]
    if len(mains) != 1 or 2 * len(mains[0].get_text(" ").split()) <= total:
        return soup
    root = mains[0]
    keep = []
    h1 = soup.find("h1")
    if h1 is not None and root not in h1.parents:
        top = h1
        for ancestor in h1.parents:
            if ancestor is body or root in ancestor.descendants:
                break
            top = ancestor
        keep.append(top)
    keep.append(root)
    keep += [
        n
        for n in soup.find_all(_is_note)
        if root not in n.parents and n.find_parent(_is_note) is None
    ]
    page = BeautifulSoup("", "lxml")
    container = page.new_tag("div")
    page.append(container)
    for el in keep:
        container.append(el.extract())
    return page


def _decode_text(data: bytes, declared: str | None = None) -> str:
    """A text file's characters, with ``\\n`` line ends, whatever encoding it was saved in.

    In order: a byte order mark; UTF-8, when every byte is valid (text in another encoding almost
    never is); the encoding the file ``declared``; UTF-8 without its stray bytes, when more of its
    non-ASCII characters are valid than not; else Windows-1252, what older Windows programs wrote.
    The last is a guess: a file in another script that declares nothing comes out as wrong
    letters. Read as UTF-8 only, these files lost every accent and curly quote without a word.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = _decode_not_utf8(data, declared)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _decode_not_utf8(data: bytes, declared: str | None) -> str:
    """``_decode_text``, past its UTF-8 step."""
    try:
        name = codecs.lookup(declared).name if declared else ""
        if name and not name.startswith("utf"):
            # Browsers read both of these as Windows-1252, which adds the curly quotes and dashes.
            return data.decode("cp1252" if name in ("ascii", "iso8859-1") else name, "replace")
    except LookupError:
        pass  # a misspelt or unknown name: as if nothing was declared
    kept = data.decode("utf-8-sig", errors="ignore")
    stray = data.decode("utf-8", errors="replace").count("\ufffd") - kept.count("\ufffd")
    if sum(not c.isascii() for c in kept) > stray:
        return kept
    return data.decode("cp1252", errors="replace")


def extract_html(html_path: Path) -> str:
    """Extract HTML to markdown-ish text: the page's own content (``_html_main``), through
    ``_soup_to_markdown``."""
    data = html_path.read_bytes()
    declared = EncodingDetector.find_declared_encoding(data, is_html=True)
    soup = BeautifulSoup(_decode_text(data, declared), "lxml")
    return _soup_to_markdown(_html_main(soup), "html")


#: A DOCX or ODT table's block in the text: the same ``table:<engine>:…:begin/end`` frame the PDF
#: splice writes (``ingest.tables``), so the chunker keeps it whole with its caption
#: (``ingest.tables_marker.TABLE_BLOCK_RE``), and a per-table marker the record counts
#: (``ingest.record``). ``fmt`` is the format, ``docx`` or ``odt``: these documents carry their
#: tables in their text, with no page to name them on.
TEXT_TABLE_MARKER = "<!-- table-extracted-by: {fmt} table={index} -->"
_TEXT_TABLE_BEGIN = "<!-- table:{fmt}:table={index}:begin -->"
_TEXT_TABLE_END = "<!-- table:{fmt}:table={index}:end -->"

# What makes a DOCX table a grid rather than a box or a page layout: the shape and cell size the
# PDF table finder asks of a table (``ingest.tables.MIN_ROWS``/``MIN_COLS``/``MAX_CELL_CHARS``,
# repeated here because ``ingest`` imports this module; a test keeps them equal).
DOCX_TABLE_MIN_ROWS = 2
DOCX_TABLE_MIN_COLS = 2
DOCX_TABLE_MAX_CELL_CHARS = 500
# A table this wide is a grid even with paragraph-sized cells (ADR-072, point 3). Structural: below
# it a long-celled table is a label beside a paragraph, which loses nothing as text.
WIDE_TABLE_MIN_COLS = 3
# A paragraph that is a table's caption ("Table 2. ...", "Table 2: ..."). The chunker joins a table
# to the paragraph set one newline before it (``ingest.chunking._split_trailing_paragraph``), so
# a caption just above its table is set that way, as the PDF splice sets it.
_DOCX_TABLE_CAPTION = re.compile(r"(?i)^(?:\*+\s*)?table\s+\d+\b")


def _docx_table_rows(table: Any) -> list[list[str]]:
    """A DOCX table as rows of cell text, one entry per grid column.

    Word repeats a merged cell in every grid position it covers; the grid shows its text once,
    so a position held by the same cell as the one to its left or above is left empty.
    """
    rows: list[list[str]] = []
    above: list[Any] = []
    for row in table.rows:
        cells = list(row.cells)
        texts: list[str] = []
        for col, cell in enumerate(cells):
            left = cells[col - 1]._tc if col else None
            up = above[col]._tc if col < len(above) else None
            texts.append("" if cell._tc is left or cell._tc is up else cell.text.strip())
        rows.append(texts)
        above = cells
    return rows


def _is_docx_grid(rows: list[list[str]]) -> bool:
    """True when the rows read as a data table: two rows and two columns holding text.

    A two-column table with a cell the size of a paragraph stays text: a label beside a paragraph
    (a form, a page laid out in a table) reads as well in order as in a grid. A table of three or
    more columns is a grid whatever its cells hold, since as text a cell loses which column it
    was in; the chunker cuts a long one into row groups (ADR-072, point 3).
    """
    if len(rows) < DOCX_TABLE_MIN_ROWS:
        return False
    width = max(len(row) for row in rows)
    filled = sum(1 for col in range(width) if any(col < len(row) and row[col] for row in rows))
    if filled < DOCX_TABLE_MIN_COLS:
        return False
    long_cell = any(len(cell) > DOCX_TABLE_MAX_CELL_CHARS for row in rows for cell in row)
    return not long_cell or filled >= WIDE_TABLE_MIN_COLS


def _table_block(rows: list[list[str]], index: int, fmt: str) -> str:
    """The rows as a framed GitHub-flavoured markdown table, the first row its header."""
    width = max(len(row) for row in rows)

    def line(cells: list[str]) -> str:
        padded = [*cells, *[""] * (width - len(cells))]
        return "| " + " | ".join(" ".join(c.split()).replace("|", r"\|") for c in padded) + " |"

    return "\n".join(
        [
            _TEXT_TABLE_BEGIN.format(fmt=fmt, index=index),
            TEXT_TABLE_MARKER.format(fmt=fmt, index=index),
            line(rows[0]),
            "| " + " | ".join(["---"] * width) + " |",
            *(line(row) for row in rows[1:]),
            _TEXT_TABLE_END.format(fmt=fmt, index=index),
        ]
    )


#: A paragraph styled as a heading is read as a paragraph when it is longer than this, in words:
#: a whole paragraph set in a heading style (one report sets its 55 key messages, 40-457 words, in
#: "Heading 3"). Structural, not tuned: the longest real heading of the 32-document format set is
#: 35 words (a book's chapter title) of 2,709, and a title of 50 words is a paragraph anywhere.
STYLED_HEADING_MAX_WORDS = 50
# A caption set in a heading style: "Table 2", "Figure 3:", "Fig. 4.", "Box 1", and the numbers a
# report prefixes with its part's initials ("Table SPM.1", "Figure ES.2"). A caption is text
# about a table or figure, not a section, and as a paragraph it joins the table that follows it.
_CAPTION_START = re.compile(
    r"(?i)^(?:table|figure|fig\.|box|chart|plate)\s+(?:[A-Z]{1,5}\.)?[A-Z]?\d+\b"
)


def _styled_heading(text: str, level: int) -> str:
    """A paragraph whose style makes it a heading, as markdown: a ``#`` line, or the plain text
    when it is a caption or a whole paragraph in a heading style (``STYLED_HEADING_MAX_WORDS``)."""
    flat = " ".join(text.split())
    if len(flat.split()) > STYLED_HEADING_MAX_WORDS or _CAPTION_START.match(flat):
        return text
    return f"{'#' * max(1, min(level, 6))} {flat}"


#: A document marks its sections by bold lines when its styles give it at most this many headings.
#: Structural, not tuned: one heading divides nothing (a title, or one section somebody styled by
#: hand). On the 18 DOCX and ODT files of the format set, the three that mix the two have one
#: styled heading each, and every file that structures itself by styles has 14 or more.
STYLED_HEADINGS_TOO_FEW = 1

#: A bold line is a heading, in such a document, when it is at most this many words:
#: the length of a section title, not of a sentence set in bold for emphasis.
BOLD_HEADING_MAX_WORDS = 14


def _is_bold_line(text: str) -> bool:
    """A line that could be a section title set in bold (or a subsection title in italic): one
    line, short, not ending like a sentence or a lead-in (``.``, ``,``, ``;``, ``:``, ``!``),
    not a caption."""
    flat = " ".join(text.split())
    return (
        "\n" not in text
        and len(flat.split()) <= BOLD_HEADING_MAX_WORDS
        and not flat.endswith((".", ",", ";", ":", "!"))
        and not _CAPTION_START.match(flat)
    )


def _docx_all_bold(item: Any, attr: str = "bold") -> bool:
    """Every run of the paragraph that holds text is bold (or ``attr="italic"``, italic): by the
    run, its character style or the paragraph's style (up its ``based on`` chain)."""

    def style_set(style: Any) -> bool | None:
        seen: set[int] = set()
        while style is not None and id(style) not in seen:
            seen.add(id(style))
            value = getattr(style.font, attr)
            if value is not None:
                return bool(value)
            style = style.base_style
        return None

    runs = [r for r in item.runs if r.text.strip()]
    if not runs:
        return False
    para = style_set(item.style)
    for run in runs:
        value = getattr(run, attr)
        if value is None and run.style is not None:
            value = style_set(run.style)
        if not (value if value is not None else para):
            return False
    return True


def _add_table(parts: list[str], block: str) -> None:
    """Append a table block, joined to the caption paragraph just above it when there is one."""
    if parts and _DOCX_TABLE_CAPTION.match(parts[-1]):
        parts[-1] += "\n" + block
    else:
        parts.append(block)


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
# Run content that is not the document's current text: deleted runs and their text, a field's
# instruction (``PAGE``, ``TOC \o``), a run's or paragraph's properties.
_DOCX_SKIP = frozenset(
    _W + t for t in ("del", "delText", "moveFrom", "instrText", "rPr", "pPr", "footnoteRef")
) | {_MC_FALLBACK}  # the copy of a drawing for older readers: its text box would read twice
# A style named for a heading level, the house styles that keep the word ("QES Heading 2").
_DOCX_HEADING_STYLE = re.compile(r"(?i)\bheading\s*([1-9])\b")
# A contents page line ("toc 1", "TOC Heading", "Contents 2"), as Word styles one.
_DOCX_CONTENTS_STYLE = re.compile(r"(?i)^(?:toc|contents)\s*(?:\d+|heading)?$")


class _DocxNotes:
    """A DOCX's footnotes and endnotes by id, numbered in the order the text cites them."""

    def __init__(self, doc: Any) -> None:
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        from docx.oxml import parse_xml

        self.text: dict[tuple[str, str], str] = {}
        self.cited: dict[tuple[str, str], str] = {}
        for rel in doc.part.rels.values():
            kind = {RT.FOOTNOTES: "footnote", RT.ENDNOTES: "endnote"}.get(rel.reltype)
            if kind is None or rel.is_external:
                continue
            root = parse_xml(rel.target_part.blob)
            for note in root.iter(_W + kind):
                note_id = note.get(_W + "id")
                if note_id is None or note.get(_W + "type") in (
                    "separator",
                    "continuationSeparator",
                ):
                    continue
                paras = [_docx_text(p, self, []) for p in note.iter(_W + "p")]
                self.text[(kind, note_id)] = " ".join(
                    " ".join(t.split()) for t in paras if t.strip()
                )

    def cite(self, kind: str, note_id: str) -> str:
        key = (kind, note_id)
        if key not in self.cited:
            n = sum(1 for k in self.cited if k[0] == kind) + 1
            self.cited[key] = str(n) if kind == "footnote" else f"e{n}"
        return self.cited[key]


def _docx_text(
    el: Any, notes: _DocxNotes | None, boxes: list[Any], pending: list[str] | None = None
) -> str:
    """A paragraph's current text in order: runs, hyperlinks and tracked insertions, never deleted
    text. A note reference becomes ``[^n]`` and its label goes to ``pending``; a text box's content
    goes to ``boxes``, read after the paragraph."""
    out: list[str] = []
    for child in el:
        tag = child.tag
        if not isinstance(tag, str) or tag in _DOCX_SKIP:
            continue
        if tag == _W + "t":
            out.append(child.text or "")
        elif tag in (_W + "tab", _W + "ptab"):
            out.append(" ")
        elif tag in (_W + "br", _W + "cr"):
            out.append("\n")
        elif tag == _W + "noBreakHyphen":
            out.append("-")
        elif tag in (_W + "footnoteReference", _W + "endnoteReference"):
            kind = "footnote" if tag == _W + "footnoteReference" else "endnote"
            note_id = child.get(_W + "id")
            if notes is not None and note_id is not None:
                label = notes.cite(kind, note_id)
                out.append(f"[^{label}]")
                if pending is not None:
                    pending.append(f"[^{label}]: {notes.text.get((kind, note_id), '')}")
        elif tag == _W + "txbxContent":
            boxes.append(child)
        else:
            out.append(_docx_text(child, notes, boxes, pending))
    return "".join(out)


def _docx_style_level(style: Any) -> int | None:
    """A paragraph style's heading level, up its ``based on`` chain: an outline level, a name
    holding "Heading N", the Title style (level 1). None for a body style."""
    seen: set[int] = set()
    while style is not None and id(style) not in seen:
        seen.add(id(style))
        outline = style.element.xpath("./w:pPr/w:outlineLvl/@w:val")
        if outline and outline[0].isdigit() and int(outline[0]) < 9:
            return int(outline[0]) + 1
        name = style.name or ""
        m = _DOCX_HEADING_STYLE.search(name)
        if m:
            return int(m.group(1))
        if name.lower() == "title":
            return 1
        style = style.base_style
    return None


def extract_docx(docx_path: Path) -> str:
    """Extract DOCX to markdown: paragraphs and tables in the order the document holds them.

    A paragraph is a heading by its style (``_docx_style_level``) or its own outline level,
    unless it is a caption or a whole paragraph (``_styled_heading``). In a document whose styles
    give it one heading or none (``STYLED_HEADINGS_TOO_FEW``), a whole bold short line
    (``_is_bold_line``) is a section and, when there are such sections, a whole italic short line
    that a plain paragraph follows is a subsection. Its text is the current
    text: tracked insertions in, deletions out. A footnote or endnote leaves ``[^n]`` where it is
    cited and its text follows the paragraph; a text box follows its paragraph too.

    A table that reads as a grid (``_is_docx_grid``) becomes a framed markdown table; any other
    (a one-cell box, a table laying out a page) gives its cells' text as paragraphs, row by row.

    Not read: headers and footers, comments, the deleted text of tracked changes.
    """
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = DocxDocument(str(docx_path))
    notes = _DocxNotes(doc)
    parts: list[str] = []
    tables = 0
    styled = [0]  # headings a style or outline level made (not its captions and paragraphs)
    bold_lines: list[int] = []  # parts that are a whole bold short line (``_is_bold_line``)
    # Parts that are a whole italic short line, not bold, followed by a plain body paragraph: a
    # subsection opens on its text. An italic line followed by a heading, another bold or
    # italic paragraph or a table is an instruction or a note (a template's italic guidance).
    italic_lines: list[int] = []
    italic_open: list[int] = []  # the italic line waiting for the paragraph after it

    def paragraph(item: Paragraph, in_body: bool = True) -> None:
        boxes: list[Any] = []
        pending: list[str] = []
        lines = [
            " ".join(line.split())
            for line in _docx_text(item._p, notes, boxes, pending).split("\n")
        ]
        text = _escape_body_hashes("\n".join(line for line in lines if line))
        if text:
            own = item._p.xpath("./w:pPr/w:outlineLvl/@w:val")
            level = (
                int(own[0]) + 1 if own and own[0].isdigit() and int(own[0]) < 9
                else _docx_style_level(item.style)
            )  # fmt: skip
            bold = level is None and in_body and _docx_all_bold(item)
            italic = level is None and in_body and not bold and _docx_all_bold(item, "italic")
            if in_body:
                if italic_open and level is None and not bold and not italic:
                    italic_lines.append(italic_open[0])
                italic_open.clear()
            if level is not None:
                text = _styled_heading(text, level)
                styled[0] += text.startswith("#")
            elif in_body and _is_bold_line(text):
                if bold:
                    bold_lines.append(len(parts))
                elif italic:
                    italic_open.append(len(parts))
            parts.append(text)
        for box in boxes:
            for p in box.iter(_W + "p"):
                paragraph(Paragraph(p, item._parent), in_body=False)
        parts.extend(pending)

    def blocks(container: Any) -> None:
        nonlocal tables
        for el in container:
            if el.tag == _W + "p":
                item = Paragraph(el, doc.part)
                if item.style is not None and _DOCX_CONTENTS_STYLE.match(item.style.name or ""):
                    continue  # a contents page line: a heading again, with its page number
                paragraph(item)
            elif el.tag == _W + "tbl":
                italic_open.clear()
                rows = _docx_table_rows(Table(el, doc.part))
                if _is_docx_grid(rows):
                    tables += 1
                    _add_table(parts, _table_block(rows, tables, "docx"))
                else:
                    parts.extend(_escape_body_hashes(c) for row in rows for c in row if c)
            elif el.tag == _W + "sdt":
                # A content control: a template's fields, a cover page, or the generated contents
                # page (its gallery says so), which is skipped like a contents line.
                gallery = el.xpath(
                    "./w:sdtPr/w:docPartObj/w:docPartGallery/@w:val", namespaces={"w": _W[1:-1]}
                )
                if gallery and "contents" in gallery[0].lower():
                    continue
                for content in el.iter(_W + "sdtContent"):
                    blocks(content)
                    break

    blocks(doc.element.body)
    if styled[0] <= STYLED_HEADINGS_TOO_FEW and bold_lines:
        # A document its styles do not divide marks its sections by bold lines, and their
        # subsections by italic lines, one level down. Italic lines alone are not read as
        # headings: without bold sections above them they are as likely emphasis or a quote.
        for i in bold_lines:
            parts[i] = f"## {parts[i]}"
        for i in italic_lines:
            parts[i] = f"### {parts[i]}"
    return "\n\n".join(parts)


def extract_rtf(rtf_path: Path) -> str:
    """Extract rtf to markdown: striprtf's plain text, a line's opening ``#`` escaped
    (``_escape_body_hashes``).

    One byte the file's code page does not define becomes a replacement mark; read strictly, it
    refused the whole document. RTF writes a character outside the first 65,536 (an emoji, a
    mathematical letter) as two halves, joined here: apart, they cannot be saved as UTF-8."""
    from striprtf.striprtf import rtf_to_text

    data = rtf_path.read_bytes()
    page = re.search(rb"\\ansicpg(\d+)", data)
    text = _decode_text(data, f"cp{page[1].decode()}" if page else None)
    plain = str(rtf_to_text(text, errors="replace"))  # type: ignore[no-untyped-call]
    whole = plain.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return _escape_body_hashes(whole)


_ODF_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_ODF_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODF_OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_ODF_DRAW = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"

#: Body elements that are not the document's text: a tracked change's *deleted* text (the
#: inserted text is in the body already), comments, field declarations, forms, and the generated
#: indexes (a contents page repeats the headings with page numbers). A bibliography is text.
_ODT_SKIP = frozenset(
    [
        (_ODF_TEXT, "tracked-changes"),
        (_ODF_OFFICE, "annotation"),
        (_ODF_OFFICE, "annotation-end"),
        (_ODF_OFFICE, "forms"),
        (_ODF_TEXT, "sequence-decls"),
        (_ODF_TEXT, "variable-decls"),
        (_ODF_TEXT, "user-field-decls"),
        (_ODF_TEXT, "dde-connection-decls"),
        (_ODF_TEXT, "table-of-content"),
        (_ODF_TEXT, "illustration-index"),
        (_ODF_TEXT, "table-index"),
        (_ODF_TEXT, "object-index"),
        (_ODF_TEXT, "user-index"),
        (_ODF_TEXT, "alphabetical-index"),
    ]
)
# A paragraph style named for a heading level ("Heading 2", stored as ``Heading_20_2``) that
# carries no outline level, and one named for a contents page line ("Contents 1", "TOC 2").
_ODT_HEADING_STYLE = re.compile(r"(?i)^heading(?:\s|_20_)?([1-9])$")
_ODT_CONTENTS_STYLE = re.compile(r"(?i)^(?:contents|toc)(?:\s|_20_)?\d*(?:\s|_20_)?(?:heading)?$")
# How far a cell's ``number-columns-repeated`` is followed: a text document's table holds a
# handful of columns, and a spreadsheet pasted into one can claim the sheet's full width.
_ODT_MAX_REPEAT = 64


def _odt_paragraph_styles(doc: Any) -> dict[str, tuple[list[str], int | None]]:
    """Paragraph style name -> (its names up the parent chain, its outline level or None)."""
    from odf.style import Style

    raw: dict[str, tuple[str, str | None, int | None]] = {}
    for container in (doc.styles, doc.automaticstyles):
        for s in container.getElementsByType(Style):
            if s.getAttribute("family") != "paragraph":
                continue
            level = s.getAttribute("defaultoutlinelevel")
            raw[str(s.getAttribute("name"))] = (
                str(s.getAttribute("displayname") or s.getAttribute("name")),
                s.getAttribute("parentstylename"),
                int(level) if level else None,
            )
    out: dict[str, tuple[list[str], int | None]] = {}
    for name, (display, parent, level) in raw.items():
        names, seen = [name, display], {name}
        while parent in raw and parent not in seen:
            seen.add(parent)
            p_display, next_parent, p_level = raw[parent]
            names += [parent, p_display]
            level = level if level is not None else p_level
            parent = next_parent
        out[name] = (names, level)
    return out


def _odt_bold_styles(doc: Any) -> dict[tuple[str, str], bool]:
    """(family, style name) -> whether the style sets its text bold, up the parent chain, for the
    paragraph and text families. A style that says nothing is left out."""
    from odf.style import Style, TextProperties

    raw: dict[tuple[str, str], tuple[str | None, bool | None]] = {}
    for container in (doc.styles, doc.automaticstyles):
        for s in container.getElementsByType(Style):
            family = str(s.getAttribute("family"))
            if family not in ("paragraph", "text"):
                continue
            weight = None
            for props in s.getElementsByType(TextProperties):
                w = props.getAttribute("fontweight")
                if w:
                    weight = str(w) in ("bold", "600", "700", "800", "900")
            raw[(family, str(s.getAttribute("name")))] = (
                s.getAttribute("parentstylename"),
                weight,
            )
    out: dict[tuple[str, str], bool] = {}
    for key, (parent, weight) in raw.items():
        seen = {key}
        while weight is None and parent is not None and (key[0], parent) in raw:
            if (key[0], parent) in seen:
                break
            seen.add((key[0], parent))
            parent, weight = raw[(key[0], parent)]
        if weight is not None:
            out[key] = weight
    return out


class _OdtReader:
    """An ODT body in document order, as markdown (``extract_odt``)."""

    def __init__(
        self,
        styles: dict[str, tuple[list[str], int | None]],
        bold: dict[tuple[str, str], bool] | None = None,
    ) -> None:
        self.styles = styles
        self.bold = bold or {}
        self.parts: list[str] = []
        self.tables = 0
        self.styled = 0  # headings from text:h or a paragraph style (not captions, paragraphs)
        self.bold_lines: list[tuple[int, str]] = []  # (part index, text) of whole bold short lines
        self.in_table = 0

    def all_bold(self, el: Any) -> bool:
        """Every character of the paragraph's text is bold, by its paragraph or span styles."""
        counts = [0, 0]  # bold, all

        def walk(node: Any, bold: bool) -> None:
            for child in node.childNodes:
                if child.nodeType == child.TEXT_NODE:
                    n = len(str(child.data).strip())
                    counts[1] += n
                    counts[0] += n if bold else 0
                elif child.nodeType == child.ELEMENT_NODE and child.qname not in _ODT_SKIP:
                    if child.qname == (_ODF_TEXT, "note"):
                        continue
                    name = str(child.getAttrNS(_ODF_TEXT, "style-name") or "")
                    walk(child, self.bold.get(("text", name), bold))

        name = str(el.getAttrNS(_ODF_TEXT, "style-name") or "")
        walk(el, self.bold.get(("paragraph", name), False))
        return counts[1] > 0 and counts[0] == counts[1]

    def inline(self, el: Any, notes: list[tuple[str, str]], boxes: list[Any]) -> str:
        """A paragraph's whole text: every run, link and field, with spacing elements as spaces.
        A note leaves its citation (``[^1]``) and goes to ``notes``; a text box goes to
        ``boxes``."""
        out: list[str] = []
        for node in el.childNodes:
            if node.nodeType == node.TEXT_NODE:
                out.append(str(node.data))
                continue
            if node.nodeType != node.ELEMENT_NODE or node.qname in _ODT_SKIP:
                continue
            ns, tag = node.qname
            if ns == _ODF_TEXT and tag == "s":
                out.append(" " * int(node.getAttrNS(_ODF_TEXT, "c") or 1))
            elif ns == _ODF_TEXT and tag == "tab":
                out.append(" ")
            elif ns == _ODF_TEXT and tag == "line-break":
                out.append("\n")
            elif ns == _ODF_TEXT and tag == "note":
                citation, body = "", ""
                for part in node.childNodes:
                    if part.nodeType != part.ELEMENT_NODE:
                        continue
                    if part.qname == (_ODF_TEXT, "note-citation"):
                        citation = self.inline(part, [], []).strip()
                    elif part.qname == (_ODF_TEXT, "note-body"):
                        body = self.flat(part, notes)
                label = citation or str(len(notes) + 1)
                out.append(f"[^{label}]")
                notes.append((label, body))
            elif ns == _ODF_DRAW and tag == "frame":
                boxes.extend(
                    c for c in node.childNodes if c.nodeType == c.ELEMENT_NODE
                    and c.qname == (_ODF_DRAW, "text-box")
                )  # fmt: skip
            else:
                out.append(self.inline(node, notes, boxes))
        return "".join(out)

    def flat(self, el: Any, notes: list[tuple[str, str]]) -> str:
        """All the text of a block container on one line: a note's body, a table cell."""
        texts: list[str] = []
        for node in el.childNodes:
            if node.nodeType != node.ELEMENT_NODE or node.qname in _ODT_SKIP:
                continue
            if node.qname in ((_ODF_TEXT, "p"), (_ODF_TEXT, "h")):
                texts.append(self.inline(node, notes, []))
            else:
                texts.append(self.flat(node, notes))
        return " ".join(" ".join(t.split()) for t in texts if t.strip())

    def heading_level(self, el: Any) -> int | None:
        """A paragraph's heading level from its style: an outline level, a "Heading N" name, the
        Title style (level 1). None for a body paragraph."""
        names, level = self.styles.get(str(el.getAttrNS(_ODF_TEXT, "style-name")), ([], None))
        if level is not None:
            return level
        for n in names:
            m = _ODT_HEADING_STYLE.match(n)
            if m:
                return int(m.group(1))
        return 1 if any(n.lower() == "title" for n in names) else None

    def paragraph(self, el: Any, level: int | None, prefix: str = "") -> None:
        notes: list[tuple[str, str]] = []
        boxes: list[Any] = []
        lines = [" ".join(line.split()) for line in self.inline(el, notes, boxes).split("\n")]
        text = _escape_body_hashes("\n".join(line for line in lines if line))
        if text:
            if level is not None:
                text = _styled_heading(text, level)
                self.styled += text.startswith("#")
            elif not self.in_table and _is_bold_line(text) and self.all_bold(el):
                self.bold_lines.append((len(self.parts), text))
            self.parts.append(text if level is not None else prefix + text)
        for box in boxes:
            self.blocks(box)
        self.parts.extend(f"[^{label}]: {body}" for label, body in notes if body)

    def table(self, el: Any) -> None:
        rows: list[list[str]] = []
        cells: list[Any] = []
        notes: list[tuple[str, str]] = []

        def collect(node: Any) -> None:
            for child in node.childNodes:
                if child.nodeType != child.ELEMENT_NODE:
                    continue
                if child.qname == (_ODF_TABLE, "table-row"):
                    row: list[str] = []
                    for cell in child.childNodes:
                        if cell.nodeType != cell.ELEMENT_NODE:
                            continue
                        repeat = int(cell.getAttrNS(_ODF_TABLE, "number-columns-repeated") or 1)
                        if cell.qname == (_ODF_TABLE, "table-cell"):
                            row.extend([self.flat(cell, notes)] * min(repeat, _ODT_MAX_REPEAT))
                            cells.append(cell)
                        elif cell.qname == (_ODF_TABLE, "covered-table-cell"):
                            row.extend([""] * min(repeat, _ODT_MAX_REPEAT))
                    while row and not row[-1]:
                        row.pop()
                    rows.append(row)
                elif child.qname[0] == _ODF_TABLE and child.qname[1] in (
                    "table-header-rows", "table-rows", "table-row-group",
                ):  # fmt: skip
                    collect(child)

        collect(el)
        rows = [r for r in rows if r] or [[]]
        if _is_docx_grid(rows):
            self.tables += 1
            _add_table(self.parts, _table_block(rows, self.tables, "odt"))
            self.parts.extend(f"[^{label}]: {body}" for label, body in notes if body)
        else:
            # A one-cell box or a table laying out the page: its cells are text, read as blocks.
            self.in_table += 1
            for cell in cells:
                self.blocks(cell)
            self.in_table -= 1

    def blocks(self, el: Any, prefix: str = "") -> None:
        for node in el.childNodes:
            if node.nodeType != node.ELEMENT_NODE or node.qname in _ODT_SKIP:
                continue
            ns, tag = node.qname
            if ns == _ODF_TEXT and tag == "h":
                self.paragraph(node, int(node.getAttrNS(_ODF_TEXT, "outline-level") or 1))
            elif ns == _ODF_TEXT and tag == "p":
                names, _ = self.styles.get(
                    str(node.getAttrNS(_ODF_TEXT, "style-name")), ([], None)
                )
                if any(_ODT_CONTENTS_STYLE.match(n) for n in names):
                    continue  # a contents page typed out by hand: the headings, with page numbers
                self.paragraph(node, self.heading_level(node), prefix)
            elif ns == _ODF_TEXT and tag == "list":
                depth = prefix.count("  ") + 1 if prefix else 0
                for item in node.childNodes:
                    if item.nodeType == item.ELEMENT_NODE and item.qname in (
                        (_ODF_TEXT, "list-item"), (_ODF_TEXT, "list-header"),
                    ):  # fmt: skip
                        self.blocks(item, "  " * depth + "- ")
            elif ns == _ODF_TABLE and tag == "table":
                self.table(node)
            elif ns == _ODF_DRAW and tag == "frame":
                for box in node.childNodes:
                    if box.nodeType == box.ELEMENT_NODE and box.qname == (_ODF_DRAW, "text-box"):
                        self.blocks(box)
            else:
                # a section, an index body (a bibliography), a numbered paragraph: its blocks
                self.blocks(node, prefix)


def extract_odt(odt_path: Path) -> str:
    """Extract ODT to markdown, in document order (KI-103).

    Headings come from ``text:h`` (its outline level) and from a paragraph style with an outline
    level, a "Heading N" name or the Title style. A paragraph keeps its whole text, its styled
    runs, links and fields included. List items become ``- `` lines; a table that reads as a grid
    becomes a framed markdown table as a DOCX's does (``_is_docx_grid``), any other gives its
    cells' text as blocks. A footnote or endnote leaves ``[^n]`` where it is cited, and its text
    follows the paragraph (or table) that cites it. Text boxes follow their paragraph.

    Not read: deleted text of tracked changes, comments, the generated contents page and other
    indexes, headers and footers (they live in the styles, not the body), images.
    """
    from odf.opendocument import load

    doc = load(str(odt_path))
    reader = _OdtReader(_odt_paragraph_styles(doc), _odt_bold_styles(doc))
    reader.blocks(doc.text)
    if reader.styled <= STYLED_HEADINGS_TOO_FEW:
        # A document its styles do not divide marks its sections by bold lines.
        for i, text in reader.bold_lines:
            reader.parts[i] = f"## {' '.join(text.split())}"
    return "\n\n".join(reader.parts)


def extract_text(path: Path) -> str:
    """Markdown -- read as-is."""
    return _decode_text(path.read_bytes())


def extract_plain_text(path: Path) -> str:
    """Plain text, read as it is but for a line's opening ``#``, escaped: in a file that is not
    markdown it is text, never a heading (``_escape_body_hashes``)."""
    return _escape_body_hashes(_decode_text(path.read_bytes()))


# Dispatch table (excludes PDF which is special-cased)
_EXTRACTORS: dict[str, Callable[[Path], str]] = {
    ".epub": extract_epub,
    ".html": extract_html,
    ".htm": extract_html,
    ".docx": extract_docx,
    ".odt": extract_odt,
    ".rtf": extract_rtf,
    ".md": extract_text,
    ".txt": extract_plain_text,
}

# All supported extensions (including PDF)
SUPPORTED_EXTENSIONS: set[str] = {".pdf", *_EXTRACTORS}

#: What actually read the bytes, per format — recorded as provenance on every document (KI-53).
#: Names the library that does the work, not the wrapper function, because that is the thing whose
#: behaviour a reader would go and check.
#:
#: Deliberately a *parallel* mapping rather than a second field on ``_EXTRACTORS``: that dict's
#: shape is walked by ``ingest.cache.extraction_fingerprint``, and a walk that trips falls back to
#: the whole-module fingerprint — which is a re-extraction of every cached document (KI-48). The
#: drift this costs is bought back by ``test_every_supported_format_names_its_extractor``.
_EXTRACTOR_NAMES: dict[str, str] = {
    ".epub": "ebooklib+bs4",
    ".html": "bs4",
    ".htm": "bs4",
    ".docx": "python-docx",
    ".odt": "odfpy",
    ".rtf": "striprtf",
    ".md": "verbatim",
    ".txt": "verbatim",
}


def extractor_name(path: Path, pdf_extractor: str = "pymupdf") -> str:
    """Name the extractor that ``extract_to_markdown`` would use for ``path``.

    Provenance, not dispatch — it must follow the same branch the extraction does, which is why
    PDFs return the configured extractor rather than a constant: that value is what selects the
    code that runs. An unsupported suffix returns ``"unknown"`` instead of raising; recording the
    absence of provenance is better than failing an ingest over a label.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return pdf_extractor
    return _EXTRACTOR_NAMES.get(suffix, "unknown")


def extract_to_markdown(
    path: Path,
    pdf_extractor: str = "pymupdf",
    keep_spaced: frozenset[str] = frozenset(),
    spacing: Mapping[str, str] | None = None,
    record: list[dict[str, Any]] | None = None,
) -> str:
    """Main entry point: extract any supported file to markdown.

    The extracted markdown is passed through ``strip_image_placeholders`` at the single
    exit so PyMuPDF4LLM image placeholders never reach the cache / chunk store (KI-14);
    the strip is a no-op for formats and documents without placeholders.

    ``keep_spaced`` and ``spacing`` are a PDF's letter-spacing ignore-list entries, and
    ``record`` collects the runs it found (ADR-056); other formats have none, because their text
    carries no spacing to misread.
    """
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        # Marker (ML-based) was removed from the production path pending the
        # RTX engine eval (scripts/eval_marker_tables.py). Surface a clear
        # error instead of silently using a different extractor.
        if pdf_extractor != "pymupdf":
            raise ValueError(
                f"Unsupported PDF extractor '{pdf_extractor}'. Only 'pymupdf' is "
                "available; Marker support was removed (see scripts/eval_marker_tables.py)."
            )
        md = extract_pdf_pymupdf(path, keep_spaced, spacing, record)
    else:
        extractor = _EXTRACTORS.get(suffix)
        if extractor is None:
            raise ValueError(f"Unsupported format: {suffix}")
        md = extractor(path)

    return strip_image_placeholders(md)


#: How the names of two kinds of file start that carry a document's extension and are not one: the
#: lock file Word keeps beside an open document (``~$paper.docx``), and the file macOS leaves on a
#: shared drive for each real one (``._paper.pdf``).
_COMPANION_PREFIXES = ("~$", "._")


def is_supported(path: Path) -> bool:
    """Whether indexing reads this file: a supported extension, and not another program's companion
    file (``_COMPANION_PREFIXES``), which failed on every run under the name of a real document."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith(
        _COMPANION_PREFIXES
    )


class IngestRefusedError(ValueError):
    """The library will not open this file: too large, or an archive shaped like a zip bomb.

    The message is a sentence for the person who added the file (docs/security.md S4, step S-1).
    """


# The supported formats that are zip archives underneath; every other format is opened as itself.
_ARCHIVE_FORMATS: dict[str, str] = {".epub": "EPUB", ".docx": "DOCX", ".odt": "ODT"}


def _size_label(n: float) -> str:
    for unit, scale in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{int(n)} bytes"


def ingest_refusal(
    path: Path,
    *,
    max_bytes: int | None = None,
    max_expanded: int | None = None,
    max_ratio: float | None = None,
) -> str | None:
    """Why the library will not open ``path``, as a sentence — or ``None`` when it may.

    Reads the file's size and, for EPUB/DOCX/ODT, the archive's central directory; decompresses
    nothing. The declared sizes can be trusted as a bound: CPython's ``zipfile`` truncates every
    entry at its declared size, and all three libraries read through it (pinned by
    ``tests/unit/ingest/test_ingest_size_caps.py``). Caps default to ``config``.

    **Deliberately unreachable from ``extract_to_markdown``.** The extraction fingerprint hashes
    that call graph, so calling this from inside it would mark every cached document stale and
    re-extract the whole corpus (KI-48). The callers are ``get_format_status`` (the add review
    sheet) and ``ingest.cache.load_or_extract`` (just before extraction).
    """
    from doc_assistant import config

    max_bytes = config.MAX_INGEST_FILE_BYTES if max_bytes is None else max_bytes
    max_expanded = config.MAX_ARCHIVE_EXPANDED_BYTES if max_expanded is None else max_expanded
    max_ratio = config.MAX_ARCHIVE_ENTRY_RATIO if max_ratio is None else max_ratio
    try:
        size = path.stat().st_size
    except OSError:
        return None  # unreadable is reported by whoever opens the file, in its own terms
    if size > max_bytes:
        log.warning("security_cap_hit", control="ingest_caps", cap="file_bytes", limit=max_bytes)
        return (
            f"This file is {_size_label(size)}, over the {_size_label(max_bytes)} limit for one "
            "document, so it was not opened."
        )
    kind = _ARCHIVE_FORMATS.get(path.suffix.lower())
    if kind is None:
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, OSError, ValueError):
        return (
            f"This {kind} file is damaged or is not a real {kind} file — its archive could not be "
            "read, so it was not opened."
        )
    expanded = sum(e.file_size for e in entries)
    if expanded > max_expanded:
        log.warning(
            "security_cap_hit", control="ingest_caps", cap="archive_bytes", limit=max_expanded
        )
        return (
            f"This {kind} would expand to {_size_label(expanded)} when opened, over the "
            f"{_size_label(max_expanded)} limit, so it was not opened."
        )
    for entry in entries:
        if entry.file_size == 0:
            continue
        if entry.compress_size == 0 or entry.file_size / entry.compress_size >= max_ratio:
            log.warning(
                "security_cap_hit", control="ingest_caps", cap="entry_ratio", limit=max_ratio
            )
            factor = (
                "without limit"
                if entry.compress_size == 0
                else f"{entry.file_size / entry.compress_size:,.0f} times over"
            )
            return (
                f"This {kind} holds a part that expands {factor} — real documents do not "
                "compress like that, zip bombs do — so it was not opened."
            )
    return None


def get_format_status(path: Path) -> tuple[bool, str | None]:
    """Returns (supported, advisory_message).

    A supported format can still be refused — too large, or an archive shaped like a zip bomb
    (``ingest_refusal``). The add review sheet shows the sentence verbatim.
    """
    ext = path.suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        refusal = ingest_refusal(path)
        return refusal is None, refusal
    advice = {
        ".doc": "DOC format is not supported. Convert to DOCX or PDF first.",
        ".tex": "LaTeX is not supported yet. Compile to PDF first.",
        ".mobi": "Kindle MOBI is not supported. Try EPUB instead.",
    }
    return False, advice.get(ext, f"Format {ext} is not supported.")
