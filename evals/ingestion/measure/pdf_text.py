"""PDF text and reading order: is the body text all there, in the right order, with nothing added?

    uv run python -m evals.ingestion.measure pdf-text HOME [LABEL] [--compare LABEL]

Truth: the publisher's XML (JATS) of the 18 journal papers (`fetch jats`), which holds the
abstract and body as paragraphs in the publisher's reading order. It was written for the journal,
not for this measure, so it is blind to the reader. What is scored is the cached markdown the app
stored for each paper in a scratch home that the app indexed (`index-home`).

Both sides become lower-case word sequences (NFKC; runs of letters and runs of digits, so a
superscript glued to its word is two words on either side), so a hyphen, a ligature or a line
break does not count; two words run together, or one split in two, does.
A paragraph's words are cut into overlapping runs of `K` words; a run is *found* when the same
run is in the stored text. Three scores per paper:

- **Body recall**: the share of the abstract's and body's runs found (formulas, figures and
  tables are left out of both sides: they have their own measures or none).
- **Order**: each paragraph found (at least half its runs) is placed where its runs sit in the
  stored text; a paragraph out of the longest in-order sequence is *out of place*.
- **Added text**: inside the body's span (from the first paragraph found to the last), the stored
  words that belong to no run of the XML at all (body, captions, tables, references, front and
  back matter). Sorted by a rule: *garbled* (a character six times running), *repeated* (the same
  words, digits aside, on three pages or more: a running line left in), *joined* (one word that
  is two words of the XML run together), *numbers* (a run mostly of digits: a table the finder
  did not frame), *other* (formulas, unframed tables of words, front matter, and text printed in
  the PDF that the XML does not hold). Added words *inside a paragraph*, between two of its
  found runs, are counted apart: they split a sentence, where they do most harm.

The body's paragraphs are the abstract's and the body's own sections: Europe PMC's XML keeps the
back matter (funding, declarations, data availability, footnotes, the reference list) inside
`<body>` in an order of its own, so those sections are left out of recall and order (their words
still count as XML text for *added*). Headings count for recall, not for order: a short heading
used twice always matches its first use.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET  # installed with odfpy, a runtime dependency

from .common import corpus_root, outputs_dir, pin_utf8_stdout
from .home import check_home, documents

CATEGORY = "pdf-text"
#: Words per run. Shorter, one wrong word loses fewer runs but more runs repeat within a paper
#: (at 6, up to 11% of a paper's body runs; at 4, 21%). Recall on the 18 papers is 0.987 at 4,
#: 0.979 at 6 and 0.971 at 8 words (2026-12-07), so the choice moves it by about 0.01.
K = 6
#: A paragraph with at least this share of its runs found is placed for the order score.
PLACED = 0.5
#: XML elements whose text is not the running body: formulas, floats, labels.
_SKIP = {
    "disp-formula",
    "inline-formula",
    "fig",
    "table-wrap",
    "table",
    "caption",
    "label",
    "graphic",
    "alternatives",
    "supplementary-material",
    "fn-group",
}
_MATHML = "{http://www.w3.org/1998/Math/MathML}"
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))
#: Letters and digits apart, on both sides: a citation superscript glued to its word in the XML
#: (*markets<sup>2</sup>*) or in the PDF text must not count as a different word.
_WORD = re.compile(r"[^\W\d_]+|\d+")
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_TABLE_BLOCK = re.compile(r"<!-- table:[^>]*:begin -->.*?<!-- table:[^>]*:end -->", re.S)
_PAGE = re.compile(r"<!-- page:(\d+) -->")
_COMMENT = re.compile(r"<!--.*?-->", re.S)


def words(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text.translate(_INVISIBLE)).lower()
    return _WORD.findall(t)


def _tag(el: Any) -> str:
    t = el.tag if isinstance(el.tag, str) else ""
    return t.split("}")[-1] if t.startswith("{") and not t.startswith(_MATHML) else t


def _text(el: Any) -> str:
    """An element's text with formulas, floats and labels left out."""
    if _tag(el) in _SKIP or str(el.tag).startswith(_MATHML):
        return " " + (el.tail or "")
    inner = (el.text or "") + "".join(_text(c) for c in el)
    return inner + (el.tail or "")


#: Back matter that Europe PMC's XML keeps inside <body> in an order of its own (funding,
#: declarations, data, footnotes, the reference list): not the body, so not scored, by type ...
_BACK_TYPES = {
    "ref-list",
    "associated-data",
    "fn-group",
    "contrib-info",
    "supplementary-material",
}
#: ... or by the section's title.
_BACK_TITLE = re.compile(
    r"^\s*(\d+\.?\s*)?(acknowledg|funding|data availab|code availab|declaration|author contrib|"
    r"competing interest|conflicts? of interest|generative ai|publisher|supporting information|"
    r"supplementary|additional (information|files)|contributor information|ethic|abbreviation|"
    r"references)",
    re.I,
)


def _title(sec: Any) -> str:
    t = sec.find("title")
    return " ".join("".join(t.itertext()).split()) if t is not None else ""


def _is_back(el: Any) -> bool:
    return _tag(el) == "sec" and bool(
        el.get("sec-type") in _BACK_TYPES or _BACK_TITLE.match(_title(el))
    )


def _paragraphs(el: Any, out: list[tuple[str, str]]) -> None:
    """Every <p> and section <title> under `el`, in document order, floats skipped."""
    for c in el:
        tag = _tag(c)
        if tag in _SKIP:
            continue
        if tag in ("p", "title"):
            out.append((tag, " ".join(((c.text or "") + "".join(_text(x) for x in c)).split())))
        else:
            _paragraphs(c, out)


def read_truth(xml: Path) -> dict[str, Any]:
    """The abstract's and body's paragraphs in order, and every word run anywhere in the XML."""
    root = ET.parse(xml).getroot()
    body: list[tuple[str, str]] = []
    meta = root.find("front/article-meta")
    for ab in meta.findall("abstract") if meta is not None else []:
        if ab.get("abstract-type") in (None, "", "summary", "structured"):
            _paragraphs([c for c in ab if not _is_back(c)], body)
    b = root.find("body")
    # Only the abstract's and the body's own sections: a nested *Ethics approval* in the
    # methods is printed in place, so it stays.
    _paragraphs([c for c in (b if b is not None else []) if not _is_back(c)], body)
    every = words(" ".join(root.itertext()))
    return {
        "paragraphs": [(k, t) for k, t in body if t],
        "all_runs": runs(every),
        "vocab": set(every),
    }


def runs(ws: list[str]) -> set[tuple[str, ...]]:
    return {tuple(ws[i : i + K]) for i in range(len(ws) - K + 1)}


def read_stored(md: str) -> tuple[list[str], list[int]]:
    """The stored text's words, tables and markers left out, with the page each sits on."""
    md = _TABLE_BLOCK.sub(" ", md)
    out: list[str] = []
    pages: list[int] = []
    page = 1
    for part in _PAGE.split(md):
        if part.isdigit():
            page = int(part)
            continue
        ws = words(_TAG.sub(" ", _COMMENT.sub(" ", part)))
        out += ws
        pages += [page] * len(ws)
    return out, pages


def _lis(seq: list[float]) -> int:
    """Length of the longest increasing subsequence."""
    import bisect

    tails: list[float] = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        tails[i : i + 1] = [x]
    return len(tails)


def score_paper(truth: dict[str, Any], stored: list[str], pages: list[int]) -> dict[str, Any]:
    at: dict[tuple[str, ...], int] = {}
    for i in range(len(stored) - K + 1):
        at.setdefault(tuple(stored[i : i + K]), i)
    total = found = 0
    placed: list[tuple[int, float]] = []
    lost: list[dict[str, Any]] = []
    spans: list[tuple[int, int, int]] = []
    scored = 0
    for n, (kind, para) in enumerate(truth["paragraphs"]):
        ws = words(para)
        pr = [tuple(ws[i : i + K]) for i in range(len(ws) - K + 1)]
        if not pr:
            continue  # a heading or line shorter than a run
        scored += kind == "p"
        hits = [at[r] for r in pr if r in at]
        total += len(pr)
        found += len(hits)
        if kind == "p" and len(hits) >= PLACED * len(pr):
            placed.append((n, statistics.median(hits)))
            spans.append((min(hits), max(hits) + K, len(ws)))
        if len(hits) < 0.9 * len(pr):
            lost.append({"n": n, "found": round(len(hits) / len(pr), 2), "start": para[:70]})
    in_order = _lis([pos for _, pos in placed])
    added = _added(truth, stored, pages, spans)
    return {
        "runs": total,
        "found": found,
        "paragraphs": scored,
        "placed": len(placed),
        "out_of_place": len(placed) - in_order,
        "body_words": added.pop("body_words"),
        **added,
        "lost": lost[:12],
    }


#: One character six times or more (*pppppppp*): a font the text layer cannot map. Six, not
#: four, so that a DNA sequence (*gggg*) does not count.
_GARBLED = re.compile(r"([^\d])\1{5,}")


def _joined(word: str, vocab: set[str]) -> bool:
    """Two words of the XML run together (a hyphen or a space the reader dropped)."""
    if word in vocab or len(word) < 6:
        return False
    return any(word[:i] in vocab and word[i:] in vocab for i in range(2, len(word) - 1))


def _added(
    truth: dict[str, Any], stored: list[str], pages: list[int], spans: list[tuple[int, int, int]]
) -> dict[str, Any]:
    """Stored words inside the body's span that no run of the XML covers, sorted by kind."""
    covered = [False] * len(stored)
    for i in range(len(stored) - K + 1):
        if tuple(stored[i : i + K]) in truth["all_runs"]:
            covered[i : i + K] = [True] * K
    lo = min((s for s, _, _ in spans), default=0)
    hi = max((e for _, e, _ in spans), default=0)
    inside = [False] * len(stored)
    for s, e, length in spans:
        if e - s <= 2 * length:  # the paragraph's own span, not one stretched by a stray run
            inside[s:e] = [True] * (e - s)
    found: list[tuple[int, int]] = []
    i = lo
    while i < hi:
        if covered[i]:
            i += 1
            continue
        j = i
        while j < hi and not covered[j]:
            j += 1
        found.append((i, j))
        i = j
    shape: dict[str, set[int]] = {}
    for i, j in found:
        shape.setdefault(" ".join(re.sub(r"\d+", "#", w) for w in stored[i:j]), set()).add(
            pages[i]
        )
    kinds: Counter[str] = Counter()
    examples: dict[str, Counter[str]] = {}
    added_inside = 0
    for i, j in found:
        ws = stored[i:j]
        key = " ".join(re.sub(r"\d+", "#", w) for w in ws)
        if any(_GARBLED.search(w) for w in ws):
            kind = "garbled"
        elif len(shape[key]) >= 3:
            kind = "repeated"  # the same words on three pages or more: a running line
        elif len(ws) == 1 and _joined(ws[0], truth["vocab"]):
            kind = "joined"
        elif len(ws) >= 3 and 2 * sum(w.isdigit() for w in ws) >= len(ws):
            kind = "numbers"  # a grid of numbers: mostly a table the finder did not frame
        else:
            kind = "other"
        kinds[kind] += len(ws)
        examples.setdefault(kind, Counter())[key[:60]] += 1
        added_inside += (j - i) * all(inside[i:j])
    return {
        "body_words": hi - lo,
        "added_words": sum(kinds.values()),
        "added_inside": added_inside,
        "added_kinds": dict(kinds),
        "added_examples": {k: c.most_common(6) for k, c in examples.items()},
    }


# ---------------------------------------------------------------- the runner


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure pdf-text")
    p.add_argument("home", help="a data home built by `index-home`")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--corpus", metavar="DIR", help="where jats/ and outputs/ are")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    from . import jats

    xml = jats.papers(corpus_root(args.corpus) / "jats")
    if not xml:
        raise SystemExit("no publisher XML: run `fetch jats` first")
    docs = {d["key"]: d for d in documents(check_home(Path(args.home)))}
    results: dict[str, Any] = {}
    for key, path in sorted(xml.items()):
        doc = docs.get(key)
        if not doc or not doc["cache"] or not Path(doc["cache"]).exists():
            results[key] = {"missing": True}
            continue
        stored, pages = read_stored(Path(doc["cache"]).read_text(encoding="utf-8"))
        results[key] = score_paper(read_truth(path), stored, pages)
    return results


def _pct(a: int, b: int) -> str:
    return f"{a / b:.3f}" if b else "n=0"


KINDS = ("repeated", "joined", "garbled", "numbers", "other")


def report(results: dict[str, Any]) -> list[str]:
    out = [
        f"{'paper':6} {'recall':>7} {'paras':>5} {'placed':>6} {'out':>4} {'added':>6} "
        f"{'inside':>6}  " + " ".join(f"{k:>8}" for k in KINDS)
    ]
    tot: Counter[str] = Counter()
    for key, r in results.items():
        if r.get("missing"):
            out.append(f"{key:6} not in the home")
            continue
        for k in ("runs", "found", "paragraphs", "placed", "out_of_place", "body_words"):
            tot[k] += r[k]
        tot["added_words"] += r["added_words"]
        tot["added_inside"] += r["added_inside"]
        for k in KINDS:
            tot[k] += r["added_kinds"].get(k, 0)
        out.append(
            f"{key:6} {_pct(r['found'], r['runs']):>7} {r['paragraphs']:>5} {r['placed']:>6} "
            f"{r['out_of_place']:>4} {_pct(r['added_words'], r['body_words']):>6} "
            f"{r['added_inside']:>6}  "
            + " ".join(f"{r['added_kinds'].get(k, 0):>8}" for k in KINDS)
        )
    out += [
        "",
        f"body recall {_pct(tot['found'], tot['runs'])} ({tot['found']:,} of {tot['runs']:,} runs "
        f"of {K} words)",
        f"paragraphs placed {tot['placed']} of {tot['paragraphs']}; out of place "
        f"{tot['out_of_place']}",
        f"added words in the body {tot['added_words']:,} of {tot['body_words']:,} "
        f"({_pct(tot['added_words'], tot['body_words'])}); inside a paragraph "
        f"{tot['added_inside']:,}; " + ", ".join(f"{k} {tot[k]:,}" for k in KINDS),
    ]
    return out


def main(argv: list[str]) -> int:
    pin_utf8_stdout()
    args = parse_args(argv)
    t0 = time.perf_counter()
    results = run(args)
    print("\n".join(report(results)))
    out_dir = outputs_dir(corpus_root(args.corpus))
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{CATEGORY}-{args.label}.json"
    dest.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(results)} papers in {time.perf_counter() - t0:.0f} s; wrote {dest}")
    if args.compare:
        base = json.loads(
            (out_dir / f"{CATEGORY}-{args.compare}.json").read_text(encoding="utf-8")
        )
        print(f"\nchange against {args.compare}:")
        for key, r in results.items():
            b = base.get(key)
            if b and not r.get("missing") and not b.get("missing"):
                print(
                    f"  {key}: recall {_pct(b['found'], b['runs'])} -> "
                    f"{_pct(r['found'], r['runs'])}, out of place {b['out_of_place']} -> "
                    f"{r['out_of_place']}, added {b['added_words']} -> {r['added_words']}"
                )
    return 0
