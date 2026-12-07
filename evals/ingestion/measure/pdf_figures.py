"""PDF figures and captions: the figure finder scored against the publishers' XML.

    uv run python -m evals.ingestion.measure pdf-figures [LABEL] [--quick] [--compare LABEL]

The finder runs as indexing runs it: `ingest.figures.detect_figure_regions`, whose regions become
the library's figure rows one for one (page, kind, caption; `reingest` renders the crops and
keeps the descriptions, which this measure does not need). No data home, no model. Truth is the
JATS XML of the 18 journal papers (`fetch jats`):

**Figures.** A found region and an XML `<fig>` match when their labels reduce to the same key
(`figure 1`, `figure 1 supplement 2`, `appendix 1 figure 3`; `jats.label_key`). Recall: XML
figures matched. Precision: labelled regions that match. eLife figure supplements and videos are
left out of the XML side: the PDF lists their captions under the main legend and the images are
online only. Regions with no label are counted apart (`no label`): they may be right but cannot
be checked by label; `caption only` counts regions with a caption and no box.

**Captions.** For each matched figure, the share of the XML caption's words (label taken off,
counted as a multiset) found in the region's caption (recall), and the share of the region's
caption words that are the XML's (precision). Reported as medians, and how many reach 0.9.

Moved from the local EDA script `ext_jats_measure.py` (2026-12-03), which read a data home's
`library.db`; the rows are the same, read here straight from the finder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from . import jats
from .common import corpus_root, outputs_dir

CATEGORY = "pdf-figures"

#: One paper per publisher of the 18, picked so each failure kind of the full set is in: short
#: captions (U02, PLOS), eLife's online-only supplements and a short caption (U06), BMC (U07),
#: Scientific Reports (V01), Frontiers (V05), a caption-only figure (V07, Nature).
QUICK = ("U02", "U06", "U07", "V01", "V05", "V07")


def pdf_of(corpus: Path, key: str) -> Path | None:
    hits = sorted((corpus / "pdf").glob(f"unseen*/{key}_*.pdf"))
    return hits[0] if hits else None


def regions(pdf: Path) -> list[dict[str, Any]]:
    from doc_assistant.ingest.figures import detect_figure_regions

    return [
        {
            "page": r.page,
            "kind": r.kind,
            "caption": r.caption or "",
            "key": jats.label_key(r.caption or ""),
            "method": r.extraction_method,
        }
        for r in detect_figure_regions(str(pdf))
    ]


def score(xml: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    xfigs, _, online = jats.xml_items(xml)
    labelled = [
        r
        for r in rows
        if r["key"] and r["key"].startswith(("figure", "appendix")) and "table" not in r["key"]
    ]
    xkeys = Counter(f["key"] for f in xfigs)
    akeys = Counter(r["key"] for r in labelled)
    recall, precision = [], []
    for f in xfigs:
        a = next((r for r in labelled if r["key"] == f["key"]), None)
        if a is None:
            continue
        xw = jats.words(jats.strip_label(f["caption"]) or f["caption"])
        aw = jats.words(jats.strip_label(a["caption"]))
        if xw:
            recall.append(round(jats.overlap(xw, aw) / sum(xw.values()), 3))
        if aw:
            precision.append(round(jats.overlap(xw, aw) / sum(aw.values()), 3))
    return {
        "xml_figures": len(xfigs),
        "online_only": len(online),
        "matched": sum((xkeys & akeys).values()),
        "regions": len(rows),
        "labelled": len(labelled),
        "no_label": sum(1 for r in rows if not r["key"]),
        "caption_only": sum(1 for r in rows if r["method"] == "caption_only"),
        "caption_recall": recall,
        "caption_precision": precision,
        "missed": [f["label"] for f in xfigs if akeys[f["key"]] == 0],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure pdf-figures")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--quick", action="store_true", help="only the quick subset (QUICK)")
    p.add_argument("--only", nargs="+", default=[], metavar="KEY", help="only these papers")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding pdf/ and jats/")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = corpus_root(args.corpus)
    results: dict[str, Any] = {}
    for key, xml in jats.papers(corpus / "jats").items():
        if (args.quick and key not in QUICK) or (args.only and key not in args.only):
            continue
        pdf = pdf_of(corpus, key)
        if pdf is None:
            print(f"  absent: the PDF of {key}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        r = score(xml, regions(pdf))
        r["seconds"] = round(time.perf_counter() - t0, 2)
        results[key] = r
    return results


def _med(xs: list[float]) -> str:
    return f"{median(xs):.2f}" if xs else "-"


def report(results: dict[str, Any]) -> list[str]:
    out = [
        f"{'paper':6} {'figures':>9} {'regions':>7} {'labelled':>8} {'no label':>8} "
        f"{'cap only':>8} {'cap R':>5} {'cap P':>5}  missed"
    ]
    t: Counter[str] = Counter()
    rec: list[float] = []
    prec: list[float] = []
    for k, r in results.items():
        out.append(
            f"{k:6} {r['matched']:>4}/{r['xml_figures']:<4} {r['regions']:>7} {r['labelled']:>8} "
            f"{r['no_label']:>8} {r['caption_only']:>8} {_med(r['caption_recall']):>5} "
            f"{_med(r['caption_precision']):>5}  {', '.join(r['missed'][:4])}"
        )
        for f in ("xml_figures", "matched", "regions", "labelled", "no_label", "caption_only"):
            t[f] += r[f]
        rec += r["caption_recall"]
        prec += r["caption_precision"]
    out.append("")
    out.append(
        f"figures ({len(results)} papers): {t['matched']} of {t['xml_figures']} matched by label "
        f"({t['matched'] / max(1, t['xml_figures']):.2f}); labelled regions that match "
        f"{t['matched']} of {t['labelled']} ({t['matched'] / max(1, t['labelled']):.2f}); "
        f"regions with no label {t['no_label']}; caption only {t['caption_only']}"
    )
    if rec:
        out.append(
            f"captions of matched figures: median word recall {_med(rec)}, "
            f"precision {_med(prec)}; mean recall {sum(rec) / len(rec):.3f}, precision "
            f"{sum(prec) / max(1, len(prec)):.3f}; recall >= 0.9 on {sum(x >= 0.9 for x in rec)} "
            f"of {len(rec)}"
        )
    return out


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    results = run(args)
    if not results:
        print("nothing scored: run `fetch pdf` and `fetch jats` first", file=sys.stderr)
        return 1
    out = outputs_dir(corpus_root(args.corpus))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{CATEGORY}-{args.label}.json"
    dest.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(report(results)))
    print(f"\n{len(results)} papers in {time.perf_counter() - t0:.0f} s; wrote {dest}")
    if args.compare:
        base = json.loads((out / f"{CATEGORY}-{args.compare}.json").read_text(encoding="utf-8"))
        print(f"\nchange against {args.compare} (only what moved):")
        for k, r in results.items():
            b = base.get(k, {})
            moved = [
                f"{c} {b.get(c)}->{v}"
                for c, v in r.items()
                if c not in ("seconds", "caption_recall", "caption_precision") and b.get(c) != v
            ]
            if moved:
                print(f"  {k}: " + ", ".join(moved))
    return 0
