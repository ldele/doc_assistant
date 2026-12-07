"""The publishers' XML (JATS) of the 18 journal papers, read as truth for tables and figures.

Europe PMC serves each open-access paper's full text as JATS XML (`fetch jats`). It is the
publisher's own record of the paper, so it names every figure and table with its caption and
gives every table's cells. It was written by the publisher, not for this measure, so it is blind
to the finder; it is also not exactly what the PDF shows (an eLife figure supplement is online
only; a table's notes may be cells in one and a footnote in the other), which each scorer says.

Shared by `pdf_tables` (cells) and `pdf_figures` (figures, captions). Moved from the local EDA
script `ext_jats_measure.py` (2026-12-03) unchanged but for the paths.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path

import defusedxml.ElementTree as ET  # installed with odfpy, a runtime dependency

#: A table is found when the pieces assigned to it hold at least this share of its cells.
FOUND_RECALL = 0.5


def papers(jats_dir: Path) -> dict[str, Path]:
    """{paper key (U01...): XML path} for the files `fetch jats` wrote (`U01_PMC123.xml`)."""
    return {p.name.split("_")[0]: p for p in sorted(jats_dir.glob("*_PMC*.xml"))}


def text_of(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))


def norm_cell(s: str) -> str:
    s = unicodedata.normalize("NFKC", s.translate(_INVISIBLE)).lower()
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"[*_`\\]|<br>", "", s)
    return re.sub(r"\s+", "", s)


def words(s: str) -> Counter:
    s = unicodedata.normalize("NFKC", s.translate(_INVISIBLE)).lower()
    return Counter(re.findall(r"[a-z0-9]+", s))


_KEY = re.compile(
    r"^(?:appendix\s*(\d+)\s*)?(fig(?:ure)?|table)s?\s*(s?\d+[a-z]?)"
    r"(?:\s*(?:figure)?\s*supplement\s*(\d+))?"
)


def label_key(text: str) -> str | None:
    """`Figure 1—figure supplement 2.` / `Fig. 1` / `Appendix 1—table 3` -> a comparable key."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"[*_]", "", t)
    t = re.sub(r"[\u2014\u2013\-.:|]+", " ", t).strip()
    m = _KEY.match(t)
    if not m:
        return None
    app, kind, num, supp = m.groups()
    kind = "figure" if kind.startswith("fig") else "table"
    key = f"{kind} {num}"
    if app:
        key = f"appendix {app} {key}"
    if supp:
        key += f" supplement {supp}"
    return key


def strip_label(text: str) -> str:
    t = re.sub(r"[*_]", "", text or "")
    return re.sub(
        r"^\s*(?:appendix\s*\d+\s*[\u2014\u2013\-]\s*)?(?:fig(?:ure)?|table)s?\.?\s*s?\d+[a-z]?"
        r"(?:\s*[\u2014\u2013\-]\s*figure\s+supplement\s+\d+)?\s*[.:|]?",
        "",
        t,
        flags=re.I,
    ).strip()


def xml_items(path: Path):
    root = ET.parse(path).getroot()
    figs, online = [], []
    for f in root.iter("fig"):
        label = f.findtext("label") or ""
        if not label:
            continue
        if re.search(r"supplement|video|source data", label, re.I):
            online.append(label.strip())  # eLife: listed under the legend, image online only
            continue
        figs.append(
            {
                "key": label_key(label),
                "label": label.strip(),
                "caption": text_of(f.find("caption")),
            }
        )
    tables = []
    for w in root.iter("table-wrap"):
        label = w.findtext("label") or ""
        rows = []
        width = 0
        for grid in w.iter("table"):  # a wrap may hold several grids (V05: model + contrasts)
            for tr in grid.iter("tr"):
                cells = [text_of(c) for c in tr if c.tag in ("td", "th")]
                width = max(
                    width, sum(int(c.get("colspan") or 1) for c in tr if c.tag in ("td", "th"))
                )
                rows.append(cells)
        cells = Counter(n for r in rows for c in r if (n := norm_cell(c)))
        tables.append(
            {
                "key": label_key(label),
                "label": label.strip(),
                "caption": text_of(w.find("caption")),
                "cells": cells,
                "shape": (len(rows), width),
            }
        )
    return figs, tables, online


def overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())
