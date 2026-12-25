"""Figure region detection + caption pairing (Phase 6 / Feature 4b).

A post-ingest enrichment layer (see "Enrichment-Layer Pattern" in
``decisions.md``). The primary extractor drops figures entirely
(``write_images=False``); this module promotes ``regions.py``'s *page-level*
figure verdict to *region-level*: find the figure bbox(es) on each figure
page, pair each with its caption, and hand the caller everything it needs to
crop a PNG and persist a ``Figure`` sidecar row.

Why sidecar, never spliced (ADR-2): figures are binary. Embedding base64 in
the markdown destroys the human-readable cache; placeholder strings without
the image are noise. So the caption text stays in the markdown untouched and
the image persists as a ``Figure`` row + a PNG under ``data/figures/``.

Region geometry (ADR-1): bboxes come from PyMuPDF geometry only. On a page
with a figure caption, the images and drawings that belong to one caption are
joined into one rectangle (ADR-070); otherwise raster image blocks for photos,
the drawing-rect union for vector charts, the largest non-text block (else
caption-only). The chart/photo/figure
*discrimination* OpenCV was once slated for is already solved by
``regions.py``'s measured signals, so OpenCV stays out of the v1 hot path; it
is a deferred refinement lever, not a dependency.

Design split (mirrors ``regions.py``): a pure core — ``pair_caption``, ``join_under_captions``,
``select_region_bboxes``, ``figure_image_path`` — exhaustively unit-testable
with no I/O, behind a thin impure PyMuPDF boundary (``detect_figure_regions``,
``render_region``).
"""

from __future__ import annotations

import base64
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol

import numpy as np
import structlog
from pydantic import BaseModel, Field, field_validator

from doc_assistant.config import (
    FIGURE_CAPTION_DESC_MIN_CHARS,
    FIGURE_DIR,
    FIGURE_MAX_AREA_FRACTION,
    FIGURE_MIN_AREA_FRACTION,
    FIGURE_PLATE_MAX_TEXT_LINES,
)

from .regions import FIGURE_CAPTION_RE, RegionKind, analyze_pages

log = structlog.get_logger(__name__)

# A bbox is (x0, y0, x1, y1) in PDF points; y increases downward.
BBox = tuple[float, float, float, float]


@dataclass
class FigureRegion:
    """One detected figure region. Pure data — no I/O, no DB.

    ``bbox`` / ``caption_bbox`` are ``None`` for a caption-only figure (a
    figure-captioned page with no detectable region). ``extraction_method``
    records which branch produced the region: ``image_block`` | ``joined``
    (several pieces under one caption, ADR-070) | ``drawing_union`` |
    ``largest_block`` | ``caption_only``.
    """

    page: int  # 1-based
    bbox: BBox | None
    kind: RegionKind
    caption: str | None
    caption_bbox: BBox | None
    extraction_method: str


# ============================================================
# Pure core — geometry & caption pairing (no I/O)
# ============================================================


# A region must span at least this many PDF points in BOTH dimensions to be
# croppable. PyMuPDF's PNG writer raises "Invalid bandwriter header dimensions"
# on a clip that rounds to zero pixels, and an inverted/degenerate rect (x1<=x0)
# would sneak past an `abs()`-based area check — so renderability is tested on
# the signed width/height, not the area.
MIN_REGION_DIM = 1.0


def _area(bbox: BBox) -> float:
    x0, y0, x1, y1 = bbox
    return abs((x1 - x0) * (y1 - y0))


def _is_renderable(bbox: BBox) -> bool:
    """True if ``bbox`` has positive, non-degenerate width and height."""
    return (bbox[2] - bbox[0]) >= MIN_REGION_DIM and (bbox[3] - bbox[1]) >= MIN_REGION_DIM


def _union(rects: list[BBox]) -> BBox:
    """Bounding rectangle of one-or-more bboxes."""
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _clip(bbox: BBox, page_bbox: BBox) -> BBox:
    """Intersect ``bbox`` with the page rectangle."""
    return (
        max(bbox[0], page_bbox[0]),
        max(bbox[1], page_bbox[1]),
        min(bbox[2], page_bbox[2]),
        min(bbox[3], page_bbox[3]),
    )


def _vertical_gap(region_bbox: BBox, caption_bbox: BBox) -> float:
    """Vertical distance between a region and a caption block (0 if overlapping)."""
    _, ry0, _, ry1 = region_bbox
    _, cy0, _, cy1 = caption_bbox
    if cy0 >= ry1:  # caption fully below the region
        return cy0 - ry1
    if cy1 <= ry0:  # caption fully above the region
        return ry0 - cy1
    return 0.0


def select_region_bboxes(
    image_bboxes: list[BBox],
    drawing_rects: list[BBox],
    *,
    kind: RegionKind,
    page_bbox: BBox,
    min_area_fraction: float = FIGURE_MIN_AREA_FRACTION,
) -> list[tuple[BBox | None, str]]:
    """Choose figure-region bboxes from a page's geometry (ADR-1). Pure.

    Returns ``(bbox, extraction_method)`` pairs in reading order. The branches,
    in priority order:

    * **Raster** — any image block at/above ``min_area_fraction`` of the page
      becomes its own region (``image_block``). Sub-threshold blocks (logos,
      icons) and degenerate slivers are dropped here.
    * **Chart** — a ``kind == "chart"`` page with no qualifying image block
      yields one merged region: the clipped union of its drawing rects
      (``drawing_union``), kept only if it clears the area floor and is croppable.
    * **Fallback** — otherwise the largest non-text block (image or drawing)
      above the floor (``largest_block``); if nothing qualifies, a single
      ``(None, "caption_only")`` so a figure-captioned page still records a row.

    Every returned bbox is renderable (``_is_renderable``) — a region too thin
    to crop is never emitted, so the impure render path can't fault on it.
    """
    page_area = _area(page_bbox) or 1.0

    def frac(bb: BBox) -> float:
        return _area(bb) / page_area

    def keep(bb: BBox) -> bool:
        return _is_renderable(bb) and frac(bb) >= min_area_fraction

    big_images = sorted(
        (bb for bb in image_bboxes if keep(bb)),
        key=lambda bb: (bb[1], bb[0]),  # reading order: top-down, then left-right
    )
    if big_images:
        return [(bb, "image_block") for bb in big_images]

    if kind == "chart" and drawing_rects:
        union = _clip(_union(drawing_rects), page_bbox)
        if keep(union):
            return [(union, "drawing_union")]

    candidates = [bb for bb in (*image_bboxes, *drawing_rects) if _is_renderable(bb)]
    if candidates:
        largest = max(candidates, key=_area)
        if frac(largest) >= min_area_fraction:
            return [(largest, "largest_block")]

    return [(None, "caption_only")]


def pair_caption(
    region_bbox: BBox,
    caption_blocks: list[tuple[str, BBox]],
) -> tuple[str, BBox] | None:
    """Pair a region with its nearest caption block. Pure — the heart of 4b.

    ``caption_blocks`` are the ``(text, bbox)`` pairs for blocks matching
    ``FIGURE_CAPTION_RE``. The nearest by vertical gap wins; ties prefer a
    caption *below* the figure (the usual layout). Returns the chosen
    ``(text, bbox)`` (an element of ``caption_blocks``) or ``None`` when the
    list is empty.
    """
    best: tuple[str, BBox] | None = None
    best_key: tuple[float, int] | None = None
    for text, cbbox in caption_blocks:
        gap = _vertical_gap(region_bbox, cbbox)
        is_above = 1 if cbbox[3] <= region_bbox[1] else 0  # below-preferred tiebreak
        key = (gap, is_above)
        if best_key is None or key < best_key:
            best_key = key
            best = (text, cbbox)
    return best


# ---- Pieces under one caption (ADR-070) -------------------------------------
# A figure is often not one object in the file: a grid of panels, hundreds of
# tiles, a diagram of separate lines. On a page with a caption, those pieces are
# one figure.


@dataclass(frozen=True)
class _Blob:
    """Pieces that overlap or touch, held as one rectangle."""

    bbox: BBox
    pieces: int
    images: int


def _meets(a: BBox, b: BBox) -> bool:
    """True when two rectangles overlap or touch."""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _overlaps(a: BBox, b: BBox) -> bool:
    """True when two rectangles share some area (touching is not enough)."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _blobs(images: Sequence[BBox], drawings: Sequence[BBox]) -> list[_Blob]:
    """Merge the pieces that overlap or touch, so a figure of tiles is a few blobs."""
    blobs = [_Blob(bb, 1, 1) for bb in images] + [_Blob(bb, 1, 0) for bb in drawings]
    while True:
        out: list[_Blob] = []
        for blob in sorted(blobs, key=lambda b: (b.bbox[1], b.bbox[0])):
            apart: list[_Blob] = []
            for other in out:
                if _meets(blob.bbox, other.bbox):
                    blob = _Blob(
                        _union([blob.bbox, other.bbox]),
                        blob.pieces + other.pieces,
                        blob.images + other.images,
                    )
                else:
                    apart.append(other)
            apart.append(blob)
            out = apart
        if len(out) == len(blobs):
            return out
        blobs = out  # a grown rectangle may now meet one it had passed


def _side(bbox: BBox, caption_bbox: BBox) -> int:
    """-1 if ``bbox`` lies wholly above the caption, 1 if wholly below, 0 if level with it."""
    if bbox[3] <= caption_bbox[1]:
        return -1
    return 1 if bbox[1] >= caption_bbox[3] else 0


def _gather(
    blobs: Sequence[_Blob],
    caption_blocks: Sequence[tuple[str, BBox]],
    walls: Sequence[BBox],
    barred_side: int,
) -> list[list[_Blob]]:
    """Which blobs each caption takes when no caption may take one on ``barred_side``. Pure.

    Captions grow their figures one blob at a time, the nearest (blob, growing figure) pair
    first. A blob is taken only if it shares a column with what is held, and if the rectangle
    around both covers no running text and no other caption.

    A chart can be thousands of separate marks (a scatter plot), so each caption measures them all
    at once, and again only when its figure grew or its next mark went to another caption.
    """
    held: list[list[_Blob]] = [[] for _ in caption_blocks]
    if not blobs:
        return held
    x0, y0, x1, y1 = np.array([b.bbox for b in blobs], dtype=float).T
    free = np.ones(len(blobs), dtype=bool)
    extents: list[BBox] = [cbbox for _, cbbox in caption_blocks]
    # A wall already under a caption's own block (text extraction overlaps them) cannot stop it.
    barriers = [[w for w in walls if not _overlaps(w, cbbox)] for _, cbbox in caption_blocks]
    # What each caption may still take. A mark a wall keeps from it leaves for good: the figure
    # only grows, and so does what it covers.
    within = [
        np.array([_side(blob.bbox, cbbox) != barred_side for blob in blobs], dtype=bool)
        for _, cbbox in caption_blocks
    ]

    def nearest(c: int) -> tuple[float, int] | None:
        """The nearest mark this caption may take, the first of several as near."""
        left, top, right, bottom = extents[c]
        shares_a_column = np.minimum(x1, right) > np.maximum(x0, left)
        gap = np.maximum(np.maximum(top - y1, y0 - bottom), 0.0)
        gap[~(free & within[c] & shares_a_column)] = np.inf
        while True:
            i = int(np.argmin(gap))
            if gap[i] == np.inf:
                return None
            grown = _union([extents[c], blobs[i].bbox])
            if not any(_overlaps(grown, w) for w in barriers[c]):
                return float(gap[i]), i
            within[c][i] = False
            gap[i] = np.inf

    found = [nearest(c) for c in range(len(caption_blocks))]
    while True:
        candidates = [(*next_mark, c) for c, next_mark in enumerate(found) if next_mark]
        if not candidates:
            return held
        _, i, c = min(candidates)
        free[i] = False
        held[c].append(blobs[i])
        extents[c] = _union([extents[c], blobs[i].bbox])
        found = [
            nearest(k) if k == c or (mark is not None and mark[1] == i) else mark
            for k, mark in enumerate(found)
        ]


def join_under_captions(
    image_bboxes: Sequence[BBox],
    drawing_rects: Sequence[BBox],
    caption_blocks: Sequence[tuple[str, BBox]],
    text_bboxes: Sequence[BBox],
    *,
    page_bbox: BBox,
    min_area_fraction: float = FIGURE_MIN_AREA_FRACTION,
) -> list[tuple[BBox, str, tuple[str, BBox]]]:
    """Join a page's images and drawings into one figure per caption (ADR-070). Pure.

    A page sets its captions on one side of its figures, so the join is tried both ways, captions
    under their figures and captions over them, and the way that gives more captions a figure
    wins; then the one gathering more area; then captions underneath, the usual layout. Nearness
    alone would not do: a caption is often closer to the next figure than to its own. Running
    text (``text_bboxes``) and other captions are never covered.

    Returns ``(figure rectangle, extraction_method, caption)`` for every caption whose pieces
    clear the area floor, in reading order. A caption with no such pieces is absent.
    """

    def clip(rects: Sequence[BBox]) -> list[BBox]:
        clipped = (_clip(r, page_bbox) for r in rects)
        return [r for r in clipped if _is_renderable(r)]

    # A drawing with running text or a caption inside it is a frame or a background, not a piece.
    walls = [*text_bboxes, *(cbbox for _, cbbox in caption_blocks)]
    drawings = [d for d in clip(drawing_rects) if not any(_overlaps(d, w) for w in walls)]
    blobs = _blobs(clip(image_bboxes), drawings)
    page_area = _area(page_bbox) or 1.0

    def figures_for(barred_side: int) -> list[tuple[BBox, str, tuple[str, BBox]]]:
        found: list[tuple[BBox, str, tuple[str, BBox]]] = []
        held = _gather(blobs, caption_blocks, walls, barred_side)
        for caption, taken in zip(caption_blocks, held, strict=True):
            if not taken:
                continue
            bbox = _union([b.bbox for b in taken])
            if _area(bbox) / page_area < min_area_fraction:
                continue
            if sum(b.pieces for b in taken) > 1:
                method = "joined"
            else:
                method = "image_block" if taken[0].images else "largest_block"
            found.append((bbox, method, caption))
        return found

    # Barring the pieces below (1) is the captions-underneath layout; it is tried first, so it
    # wins a tie.
    best = max(
        (figures_for(1), figures_for(-1)),
        key=lambda found: (len(found), sum(_area(bbox) for bbox, _, _ in found)),
    )
    return sorted(best, key=lambda f: (f[0][1], f[0][0]))


def figure_dir(doc_hash: str) -> Path:
    """The per-document figure directory: ``FIGURE_DIR / doc_hash``."""
    return FIGURE_DIR / doc_hash


def figure_image_path(doc_hash: str, page: int, index: int) -> Path:
    """Stable on-disk path for a region's PNG. Pure → idempotent filenames.

    ``index`` is the 0-based region index in reading order on the page.
    """
    return figure_dir(doc_hash) / f"page{page}_fig{index}.png"


def stored_image(image_path: str | None) -> Path | None:
    """The image a figure row names, where it is today, or ``None``.

    Rows hold the full path, so a data folder that was moved or copied left every one of them
    pointing at the old place while the images sat in the new one (KI-79). The last two parts, the
    document's folder and the file, are the layout of :func:`figure_dir` and move with it. Only an
    image inside this library's figures folder is given (ADR-061 choice 4).
    """
    from doc_assistant.checks.stored_paths import is_confined

    if not image_path:
        return None
    # Splits on both separators, whichever system wrote the row.
    parts = PureWindowsPath(image_path)
    for path in (Path(image_path), figure_dir(parts.parent.name) / parts.name):
        if path.is_file() and is_confined(path, "figure"):
            return path
    return None


# ============================================================
# Impure boundary — opens the PDF via PyMuPDF
# ============================================================


def _block_text(block: dict[str, Any]) -> str:
    """Reconstruct a text block's string from its spans."""
    lines: list[str] = []
    for line in block.get("lines", []):
        lines.append("".join(span.get("text", "") for span in line.get("spans", [])))
    return "\n".join(lines)


def _block_size(block: dict[str, Any]) -> float:
    """The font size most of a text block's characters are set in (0 for an empty block)."""
    weight: dict[float, int] = {}
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            size = round(float(span.get("size", 0.0)), 1)
            weight[size] = weight.get(size, 0) + len(span.get("text", "").strip())
    return max(weight, key=lambda size: weight[size]) if weight else 0.0


@dataclass(frozen=True)
class TextBlock:
    """A page's text block: its text, rectangle and the font size most of it is set in."""

    text: str
    bbox: BBox
    size: float


# How far apart, in font sizes, two blocks' first lines may sit and still start on one line.
CAPTION_ROW_TOLERANCE = 0.5  # half a line: the same line, never the next
CAPTION_SIZE_TOLERANCE = 0.25  # points: one type size, allowing for rounding in the file


def caption_continuations(caption: TextBlock, blocks: Sequence[TextBlock]) -> list[TextBlock]:
    """The blocks that carry a caption on into the next columns, left to right. Pure.

    A caption under a figure that spans the page is often set across both columns, and the
    file holds each column as a block of its own: the caption block ends mid-legend and the
    rest starts in the next column on the caption's first line. A block continues the caption
    when it starts on that line, lies wholly to the right, is set in the caption's type size,
    is not a caption itself, and is no taller than the caption by more than a line (a caption's
    columns are balanced; running text beside it would run on). Structural: from how a caption
    is set, not from any corpus.
    """
    out: list[TextBlock] = []
    last = caption
    while True:
        line = max(caption.size, 1.0)
        nxt = [
            b
            for b in blocks
            if b.bbox[0] >= last.bbox[2]
            and abs(b.bbox[1] - caption.bbox[1]) <= CAPTION_ROW_TOLERANCE * line
            and abs(b.size - caption.size) <= CAPTION_SIZE_TOLERANCE
            and (b.bbox[3] - b.bbox[1]) <= (caption.bbox[3] - caption.bbox[1]) + 1.5 * line
            and not FIGURE_CAPTION_RE.search(b.text)
        ]
        if not nxt:
            return out
        last = min(nxt, key=lambda b: b.bbox[0])
        out.append(last)


def _caption_blocks(page: object) -> list[tuple[str, BBox]]:
    """Text blocks on a page whose text reads as a figure caption, with the columns that carry
    each on (``caption_continuations``). The rectangle stays the caption block's own."""
    raw = page.get_text("dict")  # type: ignore[attr-defined]
    blocks = [
        TextBlock(_block_text(block), tuple(float(v) for v in block["bbox"]), _block_size(block))  # type: ignore[arg-type]
        for block in raw.get("blocks", [])
        if block.get("type") == 0  # text blocks only
    ]
    out: list[tuple[str, BBox]] = []
    for block in blocks:
        if FIGURE_CAPTION_RE.search(block.text):
            parts = [block, *caption_continuations(block, blocks)]
            caption = re.sub(r"\s+", " ", " ".join(b.text for b in parts)).strip()
            out.append((caption, block.bbox))
    return out


# What separates running text from the words inside a figure (axis labels, box names): prose
# lines are long. Structural, from what a line of body text is in one or two columns.
PROSE_MIN_LINE_CHARS = 30  # mean characters per line
PROSE_MIN_CHARS = 60  # in the whole block: one full line, or two short ones


def is_running_text(lines: Sequence[str]) -> bool:
    """True when a text block's lines read as prose rather than as labels. Pure."""
    filled = [line.strip() for line in lines if line.strip()]
    total = sum(len(line) for line in filled)
    return total >= PROSE_MIN_CHARS and total / len(filled) >= PROSE_MIN_LINE_CHARS


def _running_text_blocks(page: object) -> list[BBox]:
    """The page's blocks of running text: what a figure's pieces are not joined across."""
    raw = page.get_text("dict")  # type: ignore[attr-defined]
    return [
        tuple(float(v) for v in block["bbox"])  # type: ignore[misc]
        for block in raw.get("blocks", [])
        if block.get("type") == 0 and is_running_text(_block_text(block).split("\n"))
    ]


def text_line_count(page: object) -> int:
    """How many non-blank text lines the page carries. Impure (reads the page).

    The input to ``is_page_scan``'s second condition. Lines rather than characters because a
    caption split across blocks — which PyMuPDF does routinely — corrupts a character measure of
    "text besides the caption" while leaving a line count intact.
    """
    raw = page.get_text("dict")  # type: ignore[attr-defined]
    return sum(
        1
        for block in raw.get("blocks", [])
        if block.get("type") == 0
        for line in block.get("lines", [])
        if "".join(span.get("text", "") for span in line.get("spans", [])).strip()
    )


def _page_geometry(page: object) -> tuple[list[BBox], list[BBox], BBox]:
    """Pull ``(image_bboxes, drawing_rects, page_bbox)`` from a PyMuPDF page."""
    raw = page.get_text("dict")  # type: ignore[attr-defined]
    image_bboxes: list[BBox] = [
        tuple(float(v) for v in b["bbox"])  # type: ignore[misc]
        for b in raw.get("blocks", [])
        if b.get("type") == 1  # raster image block
    ]
    drawing_rects: list[BBox] = []
    for drawing in page.get_drawings():  # type: ignore[attr-defined]
        rect = drawing.get("rect")
        if rect is None:
            continue
        bb: BBox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        # Drop degenerate paths (lines, rules, off-page/inverted rects); a
        # signed-dimension check, since `_area` would let an inverted rect pass.
        if _is_renderable(bb):
            drawing_rects.append(bb)
    # A page shown turned (a landscape table's) keeps the places of its words, images and drawings
    # as they are before the turn, and gives its own rectangle after it.
    pr = page.rect * page.derotation_matrix  # type: ignore[attr-defined]
    page_bbox: BBox = (float(pr.x0), float(pr.y0), float(pr.x1), float(pr.y1))
    return image_bboxes, drawing_rects, page_bbox


def is_page_scan(
    bbox: BBox | None,
    page_bbox: BBox,
    *,
    caption: str | None,
    page_text_lines: int = 0,
) -> bool:
    """True when this region is the *page itself* rather than a figure on it.

    A scanned document is one full-page image per page. With only an area **floor**
    (``FIGURE_MIN_AREA_FRACTION``) every such page qualified as a figure:
    ``hebb_1949.pdf`` yielded 365 figures for 365 pages, and 46% of the corpus's figure
    rows were page scans (measured 2026-08-08).

    **Two conditions exempt a full-page region, not one.** It must carry a caption *and* the
    page must hold at most ``FIGURE_PLATE_MAX_TEXT_LINES`` lines of text — that is, the page is
    the plate, its caption, and a running head.

    The caption alone was the original rule, reasoning that "a scanned page has no text layer, so
    there is no caption to pair". **That is false of a scan WITH OCR**, which is what three
    documents here are: the text layer puts a ``Fig. N`` block on every page, pairing succeeds,
    and every page becomes a figure. Measured 2026-08-09: **109 of 962 rows were whole pages** —
    81 of 81 in one scanned book — and **55 had already been paid for at the VLM**. The
    2026-08-08 claim that these were "109 real full-page plates" was wrong; visual inspection
    found genuine plates at 4-13 lines and pages of prose at 25-117.

    **What this deliberately does not do.** A scanned page carrying prose *and* an inline figure
    (``hodgkin_huxley_1952.pdf`` p2 — a real circuit diagram under 45 lines of text) is rejected
    with the rest. That is a measured limit, not an oversight: the figure's location lives in the
    pixels, not the text layer, and every text-geometry signal tried on 2026-08-09 — caption
    share, line count, the tallest text-free band — ranked that page *below* pages holding no
    figure at all (band 0.091 vs 0.095-0.110). Losing it beats keeping 81 pages of prose.
    Recovering it needs the pixel analysis ``regions.py`` keeps out of the v1 hot path.

    Caption-only regions (``bbox is None``) are never page scans — they exist only
    because a caption was found.
    """
    if bbox is None:
        return False
    page_area = _area(page_bbox)
    if page_area <= 0:
        return False
    if (_area(bbox) / page_area) < FIGURE_MAX_AREA_FRACTION:
        return False  # not a full-page region at all — nothing here applies
    has_caption = bool(caption and caption.strip())
    return not (has_caption and page_text_lines <= FIGURE_PLATE_MAX_TEXT_LINES)


def detect_figure_regions(pdf_path: str) -> list[FigureRegion]:
    """Detect figure regions across a PDF, paired with captions. Impure.

    Gates to ``is_figure`` pages via ``regions.analyze_pages`` (no second
    detector). On a page with captions, the pieces under each caption are one
    figure (ADR-070); large images left over pair with a caption left over, as
    before. Where no caption gathers anything, region bboxes follow ADR-1 and
    each pairs with its nearest unused caption. A region with neither a box nor
    a caption is not kept. Returns regions in (page, reading) order. A document
    with no figure page yields ``[]``. A page that cannot be read is logged and
    passed over; when that leaves nothing at all, its error is raised.
    """
    import pymupdf

    classifications = analyze_pages(pdf_path)
    kind_by_page = {c.page: c.kind for c in classifications}
    figure_pages = sorted(c.page for c in classifications if c.is_figure)
    if not figure_pages:
        return []

    out: list[FigureRegion] = []
    failed: Exception | None = None
    doc = pymupdf.open(pdf_path)  # type: ignore[no-untyped-call]
    try:
        for page_no in figure_pages:
            try:
                out += _page_regions(doc[page_no - 1], page_no, kind_by_page[page_no])
            except Exception as e:  # one page that cannot be read costs its own figures only
                log.warning(
                    "figure_page_failed", file=Path(pdf_path).name, page=page_no, error=str(e)
                )
                failed = e
    finally:
        doc.close()  # type: ignore[no-untyped-call]
    if failed is not None and not out:
        raise failed
    return out


def _page_regions(page: object, page_no: int, kind: RegionKind) -> list[FigureRegion]:
    """One page's figure regions, in reading order (:func:`detect_figure_regions`). Impure."""
    out: list[FigureRegion] = []
    image_bboxes, drawing_rects, page_bbox = _page_geometry(page)
    remaining = _caption_blocks(page)
    joined = join_under_captions(
        image_bboxes,
        drawing_rects,
        remaining,
        _running_text_blocks(page),
        page_bbox=page_bbox,
    )
    candidates: list[tuple[BBox | None, str, tuple[str, BBox] | None]]
    if joined:
        candidates = [(bbox, method, cap) for bbox, method, cap in joined]
        for _, _, cap in joined:
            remaining.remove(cap)
        # An image no caption gathered (set beside its caption, say) stays a figure.
        candidates += [
            (bbox, method, None)
            for bbox, method in select_region_bboxes(
                image_bboxes, [], kind=kind, page_bbox=page_bbox
            )
            if method == "image_block"
            and bbox is not None
            and not any(_overlaps(bbox, taken) for taken, _, _ in joined)
        ]
    else:
        candidates = [
            (bbox, method, None)
            for bbox, method in select_region_bboxes(
                image_bboxes, drawing_rects, kind=kind, page_bbox=page_bbox
            )
        ]
    # Counted once per page, not per region: the page-scan test asks about the page.
    page_lines = text_line_count(page)

    for bbox, method, own in candidates:
        caption: str | None = None
        caption_bbox: BBox | None = None
        if own is not None:
            caption, caption_bbox = own
        elif bbox is None:
            # caption-only: attach the figure caption that triggered detection
            if remaining:
                caption, caption_bbox = remaining.pop(0)
        else:
            pair = pair_caption(bbox, remaining)
            if pair is not None:
                caption, caption_bbox = pair
                remaining.remove(pair)
        if bbox is None and caption is None:
            # Nothing to show and nothing to read: a page classed a figure page whose
            # region and caption both failed. A row would report a figure that the
            # document page cannot point to (12-05 warnings measure: 3 of 3 such rows
            # were not figures).
            continue
        if is_page_scan(bbox, page_bbox, caption=caption, page_text_lines=page_lines):
            continue
        out.append(
            FigureRegion(
                page=page_no,
                bbox=bbox,
                # The page's kind, except *table*: a page holding a table and a figure
                # is kind *table*, and the figure found on it is still a figure.
                kind="figure" if kind == "table" else kind,
                caption=caption,
                caption_bbox=caption_bbox,
                extraction_method=method,
            )
        )
    return out


def render_region(page: object, bbox: BBox, out_path: Path, *, dpi: int) -> None:
    """Crop ``bbox`` from ``page`` to a PNG at ``out_path``, the way up the page is shown. Impure.

    ``bbox`` is a place on the page before it is turned, a clip one after: without the matrix a
    turned page gave the picture of another part of it."""
    import pymupdf

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rect = pymupdf.Rect(bbox) * page.rotation_matrix  # type: ignore[no-untyped-call,attr-defined]
    pix = page.get_pixmap(clip=rect, dpi=dpi)  # type: ignore[attr-defined]
    pix.save(str(out_path))


# ============================================================
# Crop restore (KI-50) — re-render a recorded region, without re-detecting it
# ============================================================
# The crops are the one part of a figure that lives outside the database, so they are the one
# part that can go missing on their own: 723 of 811 had, on the reference library, while every
# row and every paid VLM description survived intact.
#
# **This deliberately does not re-detect.** Detection is what decides *which* rectangle a
# description describes; running it again to recover a file risks moving that rectangle, and a
# description attached to a different picture is worse than a missing picture. Re-rendering the
# bbox already on the row cannot move anything — it reproduces the exact crop the description
# was written from.


@dataclass(frozen=True)
class CropRequest:
    """One recorded region to re-render. Built from a `Figure` row; this module never reads one."""

    figure_id: str
    page: int  # 1-based, as stored
    bbox: BBox
    out_path: Path


@dataclass(frozen=True)
class CropRestore:
    """What a restore pass did to one PDF.

    ``failed`` is one human-readable line per crop that could not be produced, kept rather than
    counted because the reasons differ (a page the PDF no longer has, an unreadable region) and a
    bare count would not tell anyone which.
    """

    rendered: int
    already_present: int
    failed: tuple[str, ...]


def restore_crops(
    pdf_path: Path, requests: Sequence[CropRequest], *, dpi: int, overwrite: bool = False
) -> CropRestore:
    """Re-render the requests whose PNG is missing. Idempotent; opens the PDF once.

    Present files are left alone unless ``overwrite`` — a repair pass must be safe to run twice,
    and re-rendering a crop that is already there would only risk replacing a good file at a
    different DPI than the one it was made with.

    Per-crop ``try``/``except``: one region that will not render must not cost the other 722.
    """
    if not requests:
        return CropRestore(0, 0, ())

    pending = [r for r in requests if overwrite or not r.out_path.exists()]
    already = len(requests) - len(pending)
    if not pending:
        return CropRestore(0, already, ())

    import pymupdf

    rendered = 0
    failed: list[str] = []
    doc = pymupdf.open(str(pdf_path))  # type: ignore[no-untyped-call]
    try:
        page_count = doc.page_count
        for req in pending:
            if not 1 <= req.page <= page_count:
                failed.append(f"page {req.page} is past the end of the file ({page_count} pages)")
                continue
            try:
                render_region(doc[req.page - 1], req.bbox, req.out_path, dpi=dpi)
                rendered += 1
            except Exception as e:
                log.warning(
                    "crop_restore_failed", figure_id=req.figure_id, page=req.page, error=str(e)
                )
                failed.append(f"page {req.page}: {type(e).__name__}")
    finally:
        doc.close()  # type: ignore[no-untyped-call]
    return CropRestore(rendered=rendered, already_present=already, failed=tuple(failed))


# ============================================================
# Feature 4c — VLM figure description (gated, Anthropic-only)
# ============================================================
# Turns a 4b `Figure` (caption + PNG crop) into a structured description, so
# `caption + description` becomes a retrievable `chunk_type='figure'` chunk.
# Cost-gated: only figures with a rendered PNG and a thin caption, under a
# per-doc budget (see `scripts/extract_figures` vs `scripts/describe_figures`).


class FigureDescription(BaseModel):
    """Schema-first VLM output for one figure (Anthropic tool-use validates it).

    Deliberately carries **no confidence field** — the project surfaces
    retrieval-derived uncertainty markers, never self-reported LLM confidence
    (see the roadmap's "What NOT to do"). ``axes`` / ``trend`` are nullable for
    non-plot figures (micrographs, diagrams, photos).
    """

    figure_type: str = Field(
        description="Kind of figure, e.g. 'bar chart', 'line plot', 'micrograph', "
        "'diagram', 'photo', 'schematic'."
    )
    summary: str = Field(
        description="1-3 sentence description of what the figure shows and conveys."
    )
    key_quantities: list[str] = Field(
        default_factory=list,
        description="Notable values, labels, or units visible in the figure (may be empty).",
    )
    axes: str | None = Field(
        default=None, description="x and y axis meaning if this is a plot, else null."
    )
    trend: str | None = Field(
        default=None, description="Main trend or relationship shown, if any, else null."
    )

    @field_validator("key_quantities", mode="before")
    @classmethod
    def _coerce_key_quantities(cls, value: Any) -> Any:
        """Accept the shapes the VLM actually returns, not only the one it was asked for.

        **Measured, not defensive:** 96 of 549 calls in the first full-corpus pass (17.5%)
        failed validation, and the recorded message — visible only once
        :func:`describe_error_reason` kept it — named one cause: on a figure carrying
        several values Haiku returns ``key_quantities`` as a single comma-joined *string*
        instead of a list. A forced tool-use schema constrains the shape it is asked for,
        not the shape it returns.

        The string is kept **whole** rather than split on commas. This field is display
        text (``to_text`` joins it back with "; "), so splitting buys nothing and can lose:
        we do not know where the model intended the item boundaries, and ``1,000 ms`` would
        become two quantities that were never in the figure.
        """
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [v if isinstance(v, str) else str(v) for v in value]
        return value

    def to_text(self) -> str:
        """Render to a single natural-language string for embedding."""
        parts = [self.summary.strip(), f"Figure type: {self.figure_type.strip()}."]
        if self.axes:
            parts.append(f"Axes: {self.axes.strip()}.")
        if self.trend:
            parts.append(f"Trend: {self.trend.strip()}.")
        if self.key_quantities:
            quantities = "; ".join(q.strip() for q in self.key_quantities if q.strip())
            if quantities:
                parts.append(f"Key quantities: {quantities}.")
        return " ".join(p for p in parts if p).strip()


# Skip-reason vocabulary persisted to `Figure.vlm_call_skipped_reason`.
SKIP_NO_IMAGE = "no_image"
SKIP_CAPTION_SUFFICIENT = "caption_sufficient"
SKIP_BUDGET_EXHAUSTED = "budget_exhausted"
SKIP_IMAGE_MISSING = "image_missing"


def should_describe(
    caption: str | None,
    image_path: str | None,
    *,
    min_caption_chars: int = FIGURE_CAPTION_DESC_MIN_CHARS,
) -> tuple[bool, str | None]:
    """Gate one figure (pure). Returns ``(describe?, skip_reason | None)``.

    Skips a caption-only figure (no PNG to look at) and a figure whose caption is
    already long enough to be self-describing. The per-doc budget is enforced by
    the caller, not here.
    """
    if not image_path:
        return False, SKIP_NO_IMAGE
    if caption and len(caption.strip()) >= min_caption_chars >= 1:
        return False, SKIP_CAPTION_SUFFICIENT
    return True, None


def figure_chunk_text(caption: str | None, vlm_description: str) -> str:
    """Compose the retrievable text for a figure chunk (pure): caption + description."""
    cap = (caption or "").strip()
    desc = vlm_description.strip()
    if cap and desc:
        return f"{cap}\n\n{desc}"
    return desc or cap


# ============================================================
# Where a figure BELONGS in the prose (its parent context)
# ============================================================
# A figure chunk retrieves on its own text (caption + description) but the model
# should read it inside the passage that *uses* it — "as shown in Fig. 3, the
# activation collapses" is what makes the figure mean something. Before this, a
# figure was `parent == child`: self-contained, and cited by the answer with no
# surrounding argument.

_LABEL_RE = re.compile(r"^\s*(?:figure|fig)\s*\.?\s*([0-9]+(?:\.[0-9]+)*[a-z]?)", re.IGNORECASE)
# Separators inside a reference list: "Figures 2.1 and 2.2", "Figs 2.1, 2.2", and ranges
# written with an en/em dash. Those two are spelled as \u escapes rather than glyphs: they
# must be matched (papers use them), but ruff RUF001/RUF003 reject the raw characters as
# visually ambiguous with a hyphen.
_LIST_SEP = "(?:\\s*(?:,|and|&|to|\\u2013|\\u2014|-)\\s*|\\s+)"
_WS_RE = re.compile(r"\s+")


def figure_label(caption: str | None) -> str | None:
    """The figure's number as printed — ``Figure 2.2. The revised…`` -> ``2.2``.

    Returns ``None`` when the caption does not open with a figure label, which is the
    honest answer for a caption-only row or a mis-paired block: without a label there is
    nothing to search the prose for, and guessing would attach the figure to an unrelated
    passage.
    """
    if not caption:
        return None
    match = _LABEL_RE.match(caption.strip())
    return match.group(1) if match else None


def _normalise(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def reference_pattern(label: str) -> re.Pattern[str]:
    """Matches a prose *reference* to figure ``label`` — ``Fig. 2.2``, ``Figures 2.1 and 2.2``.

    The trailing guard is load-bearing: without it ``2.2`` also matches ``2.20``, so a
    paper with twenty figures would attach figure 2.2 to figure 2.20's passage. A full stop alone
    ends a sentence (``as shown in Fig. 3.``), and "fig" has to open its word ("config 3").
    """
    return re.compile(
        rf"\bfig(?:ure)?s?\s*\.?\s*(?:[0-9][0-9.]*{_LIST_SEP})*{re.escape(label)}(?!\.?[0-9])",
        re.IGNORECASE,
    )


def find_figure_context(
    caption: str | None,
    parents: Sequence[str],
) -> tuple[int | None, str]:
    """Locate the prose parent a figure belongs to. Pure.

    Returns ``(parent_index, how)`` where ``how`` is:

    * ``"cited"`` — a parent *refers* to the figure (``as shown in Fig. 3``). This is the
      one worth having: it is the passage that uses the figure to make a point.
    * ``"placed"`` — no reference found, so the parent carrying the caption is used
      instead. Weaker but honest: it is where the figure sits on the page.
    * ``"none"`` — no label, or nothing matched. The figure stays self-contained.

    The caption is **removed from a parent before searching it**, because the caption
    itself contains the label — without that, every figure would "cite" itself and the
    ``cited`` case would never be reachable.
    """
    label = figure_label(caption)
    if label is None:
        return None, "none"
    pattern = reference_pattern(label)
    cap_norm = _normalise(caption or "")
    placed: int | None = None

    for index, parent in enumerate(parents):
        parent_norm = _normalise(parent)
        body = parent_norm.replace(cap_norm, " ") if cap_norm else parent_norm
        if pattern.search(body):
            return index, "cited"
        if placed is None and cap_norm and cap_norm in parent_norm:
            placed = index
    if placed is not None:
        return placed, "placed"
    return None, "none"


def figure_parent_text(figure_text: str, context_text: str | None) -> str:
    """The text an answer reads when a figure is retrieved.

    The figure's own text comes **first** — it is what matched the query, so burying it
    under a page of prose would invite the model to answer from the surrounding argument
    and cite the figure for it. The citing passage follows as context.
    """
    context = (context_text or "").strip()
    if not context:
        return figure_text
    return f"{figure_text}\n\n---\n\n{context}"


# ---- The VLM call (impure boundary) ----------------------------------------

_FIGURE_TOOL_NAME = "record_figure_description"

_VLM_PROMPT = (
    "You are describing a figure cropped from a scientific paper, for a retrieval "
    "index. Describe ONLY what is visibly in the image — do not invent values. "
    "Use the caption for context but describe the figure itself.\n\n"
    "Caption: {caption}\n\n"
    "Call the {tool} tool with a structured description."
)


def figure_tool() -> dict[str, Any]:
    """The Anthropic tool definition whose input schema is ``FigureDescription``."""
    return {
        "name": _FIGURE_TOOL_NAME,
        "description": "Record a structured description of the scientific figure.",
        "input_schema": FigureDescription.model_json_schema(),
    }


def build_vlm_messages(image_b64: str, media_type: str, caption: str) -> list[dict[str, Any]]:
    """Build the Anthropic ``messages`` payload (pure): an image block + a text prompt."""
    prompt = _VLM_PROMPT.format(caption=caption or "(no caption)", tool=_FIGURE_TOOL_NAME)
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": image_b64},
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


def extract_tool_use_input(content: Any) -> dict[str, Any]:
    """Pull the ``tool_use`` block's ``input`` from a Messages response (pure).

    Tolerates both SDK block objects and plain dicts, mirroring
    ``llm._extract_anthropic_text``. Raises ``ValueError`` if no tool_use block.
    """
    for block in content or []:
        btype = getattr(block, "type", None)
        if btype is None and isinstance(block, dict):
            btype = block.get("type")
        if btype != "tool_use":
            continue
        data = getattr(block, "input", None)
        if data is None and isinstance(block, dict):
            data = block.get("input")
        if isinstance(data, dict):
            return data
    raise ValueError("no tool_use block in VLM response")


class FigureDescriber(Protocol):
    """A provider-agnostic vision describer (DI seam, mirrors ``llm.LLMClient``)."""

    def describe(
        self, *, image_b64: str, media_type: str, caption: str, model: str, max_tokens: int
    ) -> FigureDescription: ...


class AnthropicVisionDescriber:
    """``FigureDescriber`` over the raw Anthropic SDK (vision + forced tool-use).

    Forces ``tool_choice`` to the figure tool so the model must return a
    schema-shaped ``tool_use`` block; the result is validated by Pydantic. No
    vendor SDK import at module load — ``anthropic`` is imported lazily here.
    """

    def __init__(self, *, api_key: str | None = None) -> None:
        from anthropic import Anthropic

        from doc_assistant.providers import credentials
        from doc_assistant.providers.llm import os_trust_http_client

        # Resolved per client (ADR-034): env key first, then the one saved in the app.
        kwargs: dict[str, Any] = {"api_key": api_key or credentials.resolve_key("anthropic")}
        http_client = os_trust_http_client()
        if http_client is not None:  # OS-trust TLS for corporate MITM proxies (KI-10)
            kwargs["http_client"] = http_client
        self._client = Anthropic(**kwargs)
        self._tool = figure_tool()

    def describe(
        self, *, image_b64: str, media_type: str, caption: str, model: str, max_tokens: int
    ) -> FigureDescription:
        # Build kwargs as a plain dict and expand — same trick as
        # llm.AnthropicClient.complete — so the loose tool/tool_choice dicts
        # don't have to satisfy the SDK's typed-overload signatures.
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "tools": [self._tool],
            "tool_choice": {"type": "tool", "name": _FIGURE_TOOL_NAME},
            "messages": build_vlm_messages(image_b64, media_type, caption),
        }
        response: Any = self._client.messages.create(**kwargs)
        return FigureDescription.model_validate(extract_tool_use_input(response.content))


# One retry, because the failure is transient rather than deterministic. The first
# full-corpus pass (2026-08-08) lost **96 of 549 calls, 17.5%**, all `ValidationError`
# — Haiku intermittently returns a tool payload that misses a required field — and the
# same crop succeeded when re-run by hand. Without this, a paid pass needs a second
# paid pass to converge.
VLM_DESCRIBE_ATTEMPTS = 2

# Cap for a persisted failure reason. Long enough to carry a pydantic message naming
# the offending field; KI-42's 30-char clamp is the counter-example.
ERROR_REASON_MAX_CHARS = 400


def describe_error_reason(exc: BaseException, *, max_chars: int = ERROR_REASON_MAX_CHARS) -> str:
    """Render a failed VLM call as a persistable ``vlm_call_skipped_reason``. Pure.

    Records the exception's **message**, not just its class. The 2026-08-08 pass wrote
    ``error: ValidationError`` 96 times and so could not say *which* field the model
    omitted — the failure was undiagnosable without paying for another run (the same
    shape as KI-42's truncated note). Whitespace is collapsed so the value stays one
    readable line in the report and one cell in the DB. A validation error is told by its fields:
    its own text quotes the description it refused, and this line goes to the log too.
    """
    from doc_assistant.logging_config import describe_validation_error

    told = describe_validation_error(exc) if callable(getattr(exc, "errors", None)) else str(exc)
    message = _normalise(told)
    if not message:
        return f"error: {type(exc).__name__}"
    reason = f"error: {type(exc).__name__}: {message}"
    if len(reason) > max_chars:
        reason = reason[: max_chars - 3].rstrip() + "..."
    return reason


def describe_figure(
    image_path: Path,
    caption: str | None,
    describer: FigureDescriber,
    *,
    model: str,
    max_tokens: int = 1024,
    attempts: int = VLM_DESCRIBE_ATTEMPTS,
) -> FigureDescription:
    """Read a figure PNG, base64-encode it, and describe it via ``describer``. Impure.

    Calls ``describer`` up to ``attempts`` times; the **last** attempt's exception
    propagates, so a deterministic failure still surfaces (with its message, via
    ``describe_error_reason``) instead of being retried into silence. The image is read
    and encoded once — a retry re-sends the same bytes, it does not re-read the file.
    """
    image_b64 = base64.standard_b64encode(image_path.read_bytes()).decode("utf-8")

    def call() -> FigureDescription:
        return describer.describe(
            image_b64=image_b64,
            media_type="image/png",
            caption=caption or "",
            model=model,
            max_tokens=max_tokens,
        )

    # Attempts before the last one swallow-and-log; the final call is outside the loop
    # so its failure is raised, not absorbed.
    for attempt in range(1, max(1, attempts)):
        try:
            return call()
        except Exception as e:
            log.warning(
                "vlm_describe_retry",
                image=image_path.name,
                attempt=attempt,
                error=describe_error_reason(e),
            )
    return call()


def load_figure_image_paths(figure_ids: list[str]) -> dict[str, str]:
    """Map ``figure_id`` → on-disk PNG path for the given figures (impure, DB read).

    Only figures whose image is on disk (:func:`stored_image`) are
    returned — a caption-only figure (no rendered region) has no image to show. Used
    by the UI to render a retrieved ``chunk_type='figure'`` chunk's PNG as an image
    element; keeping the lookup here keeps ``apps/`` a thin shell."""
    if not figure_ids:
        return {}

    from sqlalchemy import select

    from doc_assistant.db.models import Figure
    from doc_assistant.db.session import session_scope

    with session_scope() as session:
        rows = session.execute(
            select(Figure.id, Figure.image_path).where(Figure.id.in_(figure_ids))
        ).all()
    found = ((str(fid), stored_image(path)) for fid, path in rows)
    return {fid: str(path) for fid, path in found if path is not None}
