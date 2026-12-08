"""A PDF's passage text read as the page shows it, and what the reading leaves out (ADR-068).

Runs in `cache.load_or_extract` on a PDF's freshly extracted markdown, before the table splice, so
the chunks, keywords, quotes and the source viewer all read the same text. Four changes, each
recorded:

- **a line-end hyphen the page draws is kept** (point 1) where the document writes the same
  compound with a hyphen inside a line, or where both halves occur as words elsewhere in the
  document and the closed form never does (the amendment of 2026-12-08). The reader joins every
  line-end hyphen (`position-` / `wise` becomes `positionwise`); the PDF's text layer, read
  without that joining, says where each break was, and the document's own spelling and words say
  which hyphens are part of the word. A break the document gives no evidence for stays joined;
- **a page that repeats the page before is read again** (point 4, KI-57) from the PDF's text layer,
  as `extractors._recover_lost_page` does for a page the markdown lost;
- **text read off a figure leaves the passage** (point 2): the reader's `Start of picture text`
  blocks (axis ticks, legends) are kept in the record, page by page, not in the text;
- **running headers and footers leave the passage** (point 3): a line at a page's top or bottom
  that recurs on at least `RUNNING_MIN_PAGES` pages and `RUNNING_MIN_SHARE` of them. Page 1 keeps
  it, so a paper's title stays where it is first printed.

The last two take out words the page prints, so nothing is dropped unrecorded (ADR-043): the
record lists every block and line with its page, in a sidecar beside the cache
(`cache.reading_record_path`). Every rule is derived from the document itself; no word list and no
constant tuned to one library (the robustness contract).

The whole module is hashed into the PDF fingerprint (`cache._table_fingerprint`), so a change here
re-reads PDFs and nothing else. A failure anywhere returns the text unchanged with the error in
the record: a reading that raises would be worse than the faults it fixes.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import structlog

from doc_assistant.ingest.chunking import PAGE_MARKER

log = structlog.get_logger(__name__)

#: A running line must recur on at least this many pages... (structural: two pages can share a
#: line by chance, a section heading say; three in the same top or bottom slot is a header).
RUNNING_MIN_PAGES = 3
#: ...and on at least this share of the document's pages, so a 300-page book's chapter heading
#: repeated on its chapter's 4 pages is not called the book's running header.
RUNNING_MIN_SHARE = 0.2
#: Lines shorter than this are page numbers and stray marks once digits are folded; not a header.
RUNNING_MIN_CHARS = 4
#: How many lines at each end of a page are looked at for a running line.
RUNNING_EDGE_LINES = 2
#: How many examples of each change the extraction record carries (the sidecar keeps them all).
EXAMPLES_KEPT = 5
#: The sidecar's shape. 2: each kept hyphen says which evidence kept it (`by`).
READING_VERSION = 2

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
_MD_DECOR = re.compile(r"[#*_`~>|]+")
# The reader's frame around text it read off a figure (pymupdf4llm), emphasis and `<br>` included.
_PICTURE_TEXT = re.compile(
    r"\**-{3,} Start of picture text -{3,}\**(?:<br>)?.*?\**-{3,} End of picture text -{3,}\**"
    r"(?:<br>)?",
    re.DOTALL,
)
_BLANK_RUN = re.compile(r"\n{3,}")
# A caption's label: the word and its number, maybe "continued" (a caption begun on a page before).
_CAPTION_LABEL = re.compile(r"(?i)^(fig(ure)?|table|tab)\.?\s*[0-9IVXLC]+")
# A word broken at a line end in the text layer: letters, a hyphen, the line break, letters. Some
# typesetters follow the drawn hyphen with a soft hyphen (U+00AD); a soft hyphen alone is the PDF
# marking a typesetting break, so it is not matched and the reader's join stands.
_LINE_END_BREAK = re.compile(r"([A-Za-z]+)-\u00ad?[ \t]*\n[ \t]*([A-Za-z]+)")
# The text layer keeps typographic ligatures (`speci\ufb01c`) that the stored markdown writes as
# letters; the hyphen pass reads the layer with them spelled out, or a break never matches.
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)
# A word, for the document's word counts: a run of letters, any script.
_WORD = re.compile(r"[^\W\d_]+")


# ============================================================
# Pages
# ============================================================


def page_segments(markdown: str) -> list[tuple[int, str]]:
    """The text's pages as ``(page number, text)``, in order. Text with no page marker (EPUB,
    HTML, DOCX) is one segment numbered 0."""
    marks = list(PAGE_MARKER.finditer(markdown))
    if not marks:
        return [(0, markdown)]
    out: list[tuple[int, str]] = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(markdown)
        out.append((int(m.group(1)), markdown[m.end() : end]))
    return out


def _split(markdown: str) -> tuple[str, list[tuple[str, int, str]]]:
    """``markdown`` as its text before the first marker, then ``(marker, page, text)`` per page,
    so :func:`_join` puts back every byte the pages do not change."""
    marks = list(PAGE_MARKER.finditer(markdown))
    if not marks:
        return markdown, []
    pages = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(markdown)
        pages.append((m.group(0), int(m.group(1)), markdown[m.end() : end]))
    return markdown[: marks[0].start()], pages


def _join(head: str, pages: Sequence[tuple[str, int, str]]) -> str:
    return head + "".join(marker + text for marker, _, text in pages)


# ============================================================
# Running lines (point 3) — also the session-2 report's flag
# ============================================================


def fold(line: str) -> str:
    """A line as compared across pages: markdown decoration, digits and case folded away."""
    text = _MD_DECOR.sub(" ", line)
    text = _DIGITS.sub("#", text)
    return _SPACES.sub(" ", text).strip().lower()


def edge_lines(text: str) -> list[str]:
    """A page's first and last `RUNNING_EDGE_LINES` non-empty lines, stripped."""
    lines = [ln for ln in (s.strip() for s in text.splitlines()) if ln]
    if len(lines) <= 2 * RUNNING_EDGE_LINES:
        return lines
    return lines[:RUNNING_EDGE_LINES] + lines[-RUNNING_EDGE_LINES:]


def _could_run(line: str) -> bool:
    """Whether a page-edge line may be a running line at all: a table row (a header repeated
    over a long table's pages), an image or picture-text frame, and a caption's label standing on
    its own line (`Figure 3.`, `Table 2`) are content, not furniture."""
    if line.startswith("|") or "picture text" in line.lower():
        return False
    return not _CAPTION_LABEL.match(_MD_DECOR.sub(" ", line).strip())


def running_lines(segments: Sequence[tuple[int, str]]) -> dict[str, int]:
    """Folded lines that recur at a page's top or bottom, with how many pages carry each."""
    pages = [s for s in segments if s[1].strip()]
    if len(pages) < RUNNING_MIN_PAGES:
        return {}
    counts: Counter[str] = Counter()
    for _, text in pages:
        counts.update({fold(ln) for ln in edge_lines(text) if _could_run(ln)})
    floor = max(RUNNING_MIN_PAGES, RUNNING_MIN_SHARE * len(pages))
    return {
        line: n
        for line, n in counts.items()
        if n >= floor and len(line.replace("#", "").strip()) >= RUNNING_MIN_CHARS
    }


def _drop_edge_lines(text: str, running: dict[str, int]) -> tuple[str, list[str]]:
    """``text`` without its edge lines that are running lines, and those lines as printed."""
    edges = edge_lines(text)
    targets = [ln for ln in edges if _could_run(ln) and fold(ln) in running]
    if not targets:
        return text, []
    out = text.splitlines(keepends=True)
    removed: list[str] = []
    for target in targets:
        # The first matching line from the top for a top edge, from the bottom for a bottom one.
        top = edges.index(target) < RUNNING_EDGE_LINES
        order = range(len(out)) if top else range(len(out) - 1, -1, -1)
        for i in order:
            if out[i].strip() == target:
                removed.append(target)
                del out[i]
                break
    return "".join(out), removed


# ============================================================
# Hyphens (point 1)
# ============================================================


def _hyphenated_inline(markdown: str) -> set[str]:
    """Compounds the document writes with a hyphen inside a line, lower-cased: its own spelling."""
    return {
        m.group(0).lower()
        for m in re.finditer(r"(?<![A-Za-z-])[A-Za-z]+-[A-Za-z]+(?![A-Za-z])", markdown)
    }


def document_words(layers: Sequence[str]) -> Counter[str]:
    """Each word of the document, lower-cased, counted outside the line-end breaks: the words
    point 1's second rule reads. A break's two halves are left out, so a word split at a line end
    neither counts as its halves nor as its closed form."""
    words: Counter[str] = Counter()
    for layer in layers:
        words.update(w.lower() for w in _WORD.findall(_LINE_END_BREAK.sub(" ", layer)))
    return words


def keep_line_end_hyphens(
    page_text: str, layer: str, spelled: set[str], words: Counter[str] | None = None
) -> tuple[str, list[tuple[str, str]]]:
    """``page_text`` with the hyphens the page draws at a line end put back where the document
    gives evidence for them, and each compound restored with the evidence that kept it.

    ``layer`` is the page's text layer read without the reader's joining. Two kinds of evidence,
    both the document's own (ADR-068 point 1 and its amendment): ``spelled``, its compounds
    written with a hyphen inside a line (:func:`_hyphenated_inline`), gives ``"spelled"``;
    ``words``, its word counts outside the breaks (:func:`document_words`), gives ``"words"``
    when both halves occur as words and the closed form never does. A joined form is restored
    only when every occurrence of it on the page comes from a break, so a word the paper writes
    both ways (`multihead` in one place, `multi-head` in another) is never changed where the
    page shows it closed."""
    breaks: Counter[tuple[str, str]] = Counter(
        (m.group(1), m.group(2)) for m in _LINE_END_BREAK.finditer(layer)
    )
    restored: list[tuple[str, str]] = []
    for (first, second), n in breaks.items():
        compound = f"{first}-{second}"
        if compound.lower() in spelled:
            by = "spelled"
        elif (
            words is not None
            and words[first.lower()] > 0
            and words[second.lower()] > 0
            and words[(first + second).lower()] == 0
        ):
            by = "words"
        else:
            continue
        joined = re.compile(rf"(?<![A-Za-z]){re.escape(first + second)}(?![A-Za-z])")
        if len(joined.findall(page_text)) != n:
            continue
        page_text = joined.sub(compound, page_text)
        restored.extend([(compound, by)] * n)
    return page_text, restored


# ============================================================
# The whole reading
# ============================================================


def _layer(doc: Any, index: int, dehyphenate: bool) -> str:
    import pymupdf

    flags = pymupdf.TEXTFLAGS_TEXT
    flags = flags | pymupdf.TEXT_DEHYPHENATE if dehyphenate else flags & ~pymupdf.TEXT_DEHYPHENATE
    return str(doc[index].get_text("text", flags=flags))


def read_as_the_page_shows(original: Path, markdown: str) -> tuple[str, dict[str, Any]]:
    """``markdown`` with ADR-068's four changes, and the record of each (the sidecar's body).

    Never raises: a failure returns ``markdown`` unchanged and the error in the record."""
    record: dict[str, Any] = {
        "version": READING_VERSION,
        "hyphens_kept": [],
        "pages_read_again": [],
        "figure_texts": [],
        "running_lines": [],
        "error": None,
    }
    head, pages = _split(markdown)
    if not pages:
        return markdown, record
    try:
        import pymupdf

        doc = pymupdf.open(str(original))  # type: ignore[no-untyped-call]
        try:
            pages = _read_again(doc, pages, record)
            pages = _keep_hyphens(doc, pages, head, record)
        finally:
            doc.close()  # type: ignore[no-untyped-call]
        pages = _take_out_figure_text(pages, record)
        pages = _take_out_running_lines(pages, record)
    except Exception as e:
        log.warning("reading_skipped", file=original.name, error=f"{type(e).__name__}: {e}")
        record["error"] = f"{type(e).__name__}: {e}"
        return markdown, record
    log.info(
        "reading_done",
        file=original.name,
        hyphens_kept=len(record["hyphens_kept"]),
        pages_read_again=len(record["pages_read_again"]),
        figure_texts=len(record["figure_texts"]),
        running_lines=len(record["running_lines"]),
    )
    return _join(head, pages), record


def _read_again(
    doc: Any, pages: list[tuple[str, int, str]], record: dict[str, Any]
) -> list[tuple[str, int, str]]:
    out = list(pages)
    for i in range(1, len(out)):
        marker, page, text = out[i]
        if not text.strip() or text.strip() != pages[i - 1][2].strip():
            continue
        if not 0 < page <= len(doc):
            continue
        layer = _layer(doc, page - 1, dehyphenate=True).strip()
        if layer and layer != text.strip():
            out[i] = (marker, page, f"\n{layer}\n")
            record["pages_read_again"].append(page)
    return out


def _keep_hyphens(
    doc: Any, pages: list[tuple[str, int, str]], head: str, record: dict[str, Any]
) -> list[tuple[str, int, str]]:
    spelled = _hyphenated_inline(_join(head, pages))
    layers = [_layer(doc, i, dehyphenate=False).translate(_LIGATURES) for i in range(len(doc))]
    words = document_words(layers)
    out = []
    for marker, page, text in pages:
        if 0 < page <= len(doc):
            text, restored = keep_line_end_hyphens(text, layers[page - 1], spelled, words)
            record["hyphens_kept"].extend(
                {"page": page, "word": w, "by": by} for w, by in restored
            )
        out.append((marker, page, text))
    return out


def _take_out_figure_text(
    pages: list[tuple[str, int, str]], record: dict[str, Any]
) -> list[tuple[str, int, str]]:
    out = []
    for marker, page, text in pages:
        blocks = _PICTURE_TEXT.findall(text)
        if blocks:
            text = _BLANK_RUN.sub("\n\n", _PICTURE_TEXT.sub("", text))
            record["figure_texts"].extend({"page": page, "text": b} for b in blocks)
        out.append((marker, page, text))
    return out


def _take_out_running_lines(
    pages: list[tuple[str, int, str]], record: dict[str, Any]
) -> list[tuple[str, int, str]]:
    running = running_lines([(page, text) for _, page, text in pages])
    if not running:
        return pages
    found: dict[str, dict[str, Any]] = {}
    out = []
    for marker, page, text in pages:
        if page > 1:
            text, removed = _drop_edge_lines(text, running)
            for line in removed:
                entry = found.setdefault(fold(line), {"line": line, "pages": []})
                entry["pages"].append(page)
        out.append((marker, page, text))
    record["running_lines"] = list(found.values())
    return out


def without_running_lines(markdown: str) -> str:
    """``markdown`` with its running lines taken out of every page but the first, as the reading
    takes them out of the passages: for a pass that reads the cached text itself (the reference
    list, where an eLife header otherwise lands between two entries)."""
    head, pages = _split(markdown)
    if not pages:
        return markdown
    return _join(head, _take_out_running_lines(pages, {}))


def summary(record: dict[str, Any] | None) -> dict[str, Any]:
    """What the extraction record carries of a reading: a count per change and the first
    examples. ``None`` (no sidecar: not a PDF, or read before 0.9.0) reads as all zero, with
    ``recorded`` false."""
    if not record:
        return {
            "recorded": False,
            "hyphens_kept": 0,
            "hyphens_from_words": 0,
            "pages_read_again": [],
            "figure_texts": 0,
            "running_lines": 0,
            "running_line_removals": 0,
            "examples": {"hyphens_kept": [], "running_lines": []},
            "error": None,
        }
    lines = record.get("running_lines", [])
    return {
        "recorded": True,
        "hyphens_kept": len(record.get("hyphens_kept", [])),
        "hyphens_from_words": sum(h.get("by") == "words" for h in record.get("hyphens_kept", [])),
        "pages_read_again": list(record.get("pages_read_again", [])),
        "figure_texts": len(record.get("figure_texts", [])),
        "running_lines": len(lines),
        "running_line_removals": sum(len(e["pages"]) for e in lines),
        "examples": {
            "hyphens_kept": sorted({h["word"] for h in record.get("hyphens_kept", [])})[
                :EXAMPLES_KEPT
            ],
            "running_lines": [e["line"] for e in lines[:EXAMPLES_KEPT]],
        },
        "error": record.get("error"),
    }
