"""Score the app's text-format readers (HTML, EPUB, DOCX, ODT) against the set's truth notes.

    uv run python -m evals.ingestion.measure text-formats [label] [options]

    --quick              only the quick subset (QUICK below): one file per failure kind, ~1 min
    --only NAME ...      only these files (name or a part of it)
    --extractors FILE    read with this copy of extractors.py instead of the app's (a HEAD copy,
                         for a before/after on identical files)
    --compare LABEL      print the change against <corpus>/outputs/text-formats-<LABEL>.json
    --dump               also write each reader output to <corpus>/outputs/text-formats-md/<label>/
    --corpus DIR         the folder holding formats/ (default: local/public-corpus or
                         PV_EVAL_CORPUS)

Each file goes through the app's own entry point (`extractors.extract_to_markdown`), so what is
scored is what indexing stores. The truth is the note `text_formats_notes.py` drafted from the raw
markup before any reader ran, plus the hand decisions in hand.yaml (evals/ingestion/truth/
text-formats/; a note that may not be re-hosted is read from <corpus>/truth-local/). Writes
<corpus>/outputs/text-formats-<label>.json and prints a table per file and per format.

What is measured, per file (a share is of what the note lists; "-" where the note lists none):

- body      the note's sampled sentences (first and last of each section) found in the output.
            Matched on words only: case, punctuation and markdown are ignored, every word must be
            there in order. A miss is text lost, or text broken up (a run split across lines is
            still found; words glued together are not).
- furn      the note's furniture strings (navigation, cookie banner, running heads, contents page)
            found in the output. Lower is better.
- head      the note's headings found as markdown heading lines (any level).
- order     the share of the note's headings found as heading lines in the note's order (the
            longest common subsequence, section numbers ignored).
- hprec     the output's heading lines that are a heading of the note: below 1 means headings
            made up (a caption, a whole paragraph styled as a heading, a running head). Page
            furniture headings (a cookie banner's) count against it too.
- htext     the note's headings found anywhere in the output, as a heading or not: head < htext
            means the heading text is kept but not marked.
- grid      the note's data tables found as markdown grids (matched by their first cell).
- ttext     the note's tables whose first cell is in the output at all.
- xgrid     grids in the output that match no table of the note (a layout table read as data).
- notes     the note's footnote/endnote samples found (on their first ten words).
- refs      the note's reference samples found (on their first ten words).
- enc       encoding faults in the output: U+FFFD, mojibake sequences, and for HTML a declared
            charset other than UTF-8 (not a fault by itself; the reader ignores the declaration).
- words     output length in words.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from .common import TRUTH, corpus_root, local_truth, outputs_dir

CATEGORY = "text-formats"
REPO_NOTES = TRUTH / CATEGORY

# The quick subset (14 of 32 files, ~210k words, most of it the two EPUBs): every failure kind the
# full set showed on 2026-12-07 at least once, the smallest file that shows it chosen. The scorer
# runs the full set in ~11 s, so this is for what costs per word: indexing a fresh data home, an
# app check, reading the outputs by eye. For an indexing check, drop opticks (102k words) and
# keep relativity. Each line names what the file is there for.
QUICK = [
    # HTML: site furniture, h1 outside main, a heading split by a newline
    "html/govuk-data-protection-in-schools.html",
    "html/wikipedia-retrieval-augmented-generation.html",  # navboxes, references, data tables
    "html/python-tutorial-data-structures.html",  # footnotes in an aside outside main, code
    "html/V12-arxiv.html",  # LaTeXML: MathML, an equation laid out as a table, a data table
    # EPUB: chapter headings broken by <br>, licence boilerplate, footnotes
    "epub/gutenberg-30155-relativity.epub",
    "epub/gutenberg-33504-opticks.epub",  # the smallest EPUB with tables (6), footnotes
    # DOCX: no heading styles (bold lines only); the same document as the ODT below
    "docx/zenodo-5078227-HardwareX Template_20210707.docx",
    # long-cell tables kept as text
    "docx/zenodo-19064496-WUR_DMprotocol_TemplateAndGuidance_20240317_v13-01.docx",
    "docx/zenodo-8420533-Covid-NMA Cochrane master protocol_0809.docx",  # Title, Heading 4
    # paragraphs in Heading 3, footnotes
    "docx/zenodo-11254974-Summary for policymakers_IPBES IAS Assessment.docx",
    # ODT: KI-103 (headings, spans, notes were lost)
    "odt/zenodo-5078227-HardwareX Template_20210707.odt",  # lists, bold-only headings
    "odt/govuk-consultation-response-form.odt",  # a form: merged cells, few headings
    # captions in heading styles, footnotes
    "odt/zenodo-8064102-2023-06-21_DefiningOI_Goudarzi_IOI.odt",
    # comments, a tracked change, 57 footnotes
    "odt/zenodo-14013060-[DRAFT WITH REVIEWER COMMENTS] The Cost and Price of Public Access to "
    "Scholarly Publications A Synthesis.odt",
]

_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\ufeff\u200b\u2060"))
_NONWORD = re.compile(r"[\W_]+")
_LETTER_DIGIT = re.compile(r"(?<=[^\W\d_])(?=\d)")
_NOTE_MARK = re.compile(r"\[\^[^\]\s]+\](?!:)")
_HEADING_LINE = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_GRID_SEP = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_MOJIBAKE = re.compile("\u00c3[\u0080-\u00bf]|\u00e2\u20ac|\u00c2[\u00a0-\u00bf]")
_CHARSET = re.compile(rb"""<meta[^>]+charset=["']?([\w-]+)""", re.IGNORECASE)


def words(text: str) -> str:
    """Words only, lower case, single-spaced, padded so a substring test matches whole words.

    A letter followed by a digit is split (`elife12` -> `elife 12`): the notes read a footnote
    citation glued to its word, a reader that marks it (`eLife[^12]`) keeps the same words."""
    flat = _NONWORD.sub(" ", text.translate(_INVISIBLE).lower())
    return " " + " ".join(_LETTER_DIGIT.sub(" ", flat).split()) + " "


def found_in(sample: str, flat: str, n: int = 6) -> bool:
    """A note or reference sample is kept when any run of `n` of its words is in the output.

    Not the sample's start: the note drafter glued some publishers' name spans (`BaoJ.GanP.`),
    doubled footnote labels (`1 1 https://...`) and replaced math with a marker, and samples are
    cut at a length, so the first and last words are the unreliable ones."""
    toks = [t for t in words(sample).split() if t != "math"][:-1]
    while toks and toks[0].isdigit():  # the note's label, often doubled (`3 3 https://...`)
        toks = toks[1:]
    if len(toks) < n:
        return " " + " ".join(toks) + " " in flat if toks else False
    return any(" " + " ".join(toks[i : i + n]) + " " in flat for i in range(len(toks) - n + 1))


def load_extractors(path: str | None):
    if path is None:
        from doc_assistant.ingest import extractors

        return extractors
    spec = importlib.util.spec_from_file_location("extractors_alt", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def grids(md: str) -> list[str]:
    """Markdown grids in the output: runs of `|` lines holding a separator row."""
    out, run = [], []
    for line in [*md.splitlines(), ""]:
        if line.lstrip().startswith("|"):
            run.append(line.strip())
            continue
        if any(_GRID_SEP.match(x) for x in run):
            out.append(words("\n".join(run)))
        run = []
    return out


def heading_match(a: str, b: str) -> bool:
    """Same heading, allowing a section number on one side only (`3.1 Methods` vs `Methods`)."""
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return (
        len(short.strip()) >= 6
        and long_.endswith(short)
        and re.fullmatch(r" [\d ]+[a-z]?", long_[: -len(short)] + " ") is not None
    )


def cell_key(t: dict) -> str:
    """A table's first cell as words, math markers out (`<math> and <math>` leaves `and`)."""
    toks = [w for w in words(t.get("first_cell") or "").split() if w != "math"]
    return " " + " ".join(toks) + " " if len(" ".join(toks)) >= 3 else " "


def head_key(h: str) -> str:
    """A heading without its section number, for the order measure (`heading_match`, as a key)."""
    m = re.match(r" [\d ]+[a-z]? (.*)$", h)
    return " " + m.group(1) if m and len(m.group(1).strip()) >= 6 else h


def lcs(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence: the note's headings found in the note's order."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def share(hit: int, n: int) -> float | None:
    return round(hit / n, 3) if n else None


def score(note: dict, md: str, raw: bytes, fmt: str) -> dict:
    flat = words(md)
    r: dict = {"words": len(flat.split())}

    # body: sampled sentences
    samples = [
        (s["heading"], k, s[k]) for s in note["sections"] for k in ("first", "last") if s.get(k)
    ]
    # A note mark (`[^3]`) is markup: the DOCX notes leave it out of a sentence, the ODT notes keep
    # its label glued on, so a sentence is kept when it matches with the marks out or as labels.
    unmarked = words(_NOTE_MARK.sub("", md))
    lost = [
        {"section": h, "which": k, "sentence": t[:120]}
        for h, k, t in samples
        if words(t) not in flat and words(t) not in unmarked
    ]
    r["body"] = share(len(samples) - len(lost), len(samples))
    r["body_lost"] = lost

    # furniture
    furn = note.get("furniture") or []
    kept = [f for f in furn if words(f["string"]).strip() and words(f["string"]) in flat]
    r["furn"] = share(len(kept), len(furn))
    r["furn_kept"] = [f"{f['kind']}: {f['string'][:60]}" for f in kept]

    # headings
    out_heads = [words(h) for h in _HEADING_LINE.findall(md)]
    note_heads = [words(h["text"]) for h in note["headings"]]
    found = [any(heading_match(n, o) for o in out_heads) for n in note_heads]
    ordered = lcs([head_key(h) for h in note_heads], [head_key(h) for h in out_heads])
    r["head"] = share(sum(found), len(note_heads))
    r["order"] = share(ordered, len(note_heads))
    r["htext"] = share(sum(n in flat for n in note_heads), len(note_heads))
    r["hprec"] = share(
        sum(any(heading_match(n, o) for n in note_heads) for o in out_heads), len(out_heads)
    )
    r["head_missed"] = [
        h["text"][:80] for h, f in zip(note["headings"], found, strict=True) if not f
    ]
    r["head_extra"] = [
        o.strip()[:80] for o in out_heads if not any(heading_match(n, o) for n in note_heads)
    ][:40]
    r["heads_out"] = len(out_heads)

    # tables
    gs = grids(md)
    tabs = note.get("tables") or []
    used: set[int] = set()
    as_grid = 0
    for t in tabs:
        fc = cell_key(t)
        if not fc.strip():
            continue
        i = next((i for i, g in enumerate(gs) if i not in used and fc in g), None)
        if i is not None:
            used.add(i)
            as_grid += 1
    r["grid"] = share(as_grid, len(tabs))
    r["ttext"] = share(
        sum(1 for t in tabs if cell_key(t).strip() and cell_key(t) in flat), len(tabs)
    )
    r["xgrid"] = len(gs) - len(used)

    # notes and references
    nsamp = [s for v in (note.get("notes") or {}).values() for s in v["samples"]]
    r["notes"] = share(sum(found_in(s, flat) for s in nsamp), len(nsamp))
    rsamp = (note.get("references") or {}).get("samples") or []
    r["refs"] = share(sum(found_in(s, flat) for s in rsamp), len(rsamp))

    # encoding
    enc = md.count("\ufffd") + len(_MOJIBAKE.findall(md))
    r["enc"] = enc
    if fmt == "html":
        m = _CHARSET.search(raw[:4096])
        if m and m.group(1).lower().replace(b"_", b"-") not in (b"utf-8", b"utf8"):
            r["charset"] = m.group(1).decode()
    return r


COLS = [
    "body",
    "furn",
    "head",
    "order",
    "hprec",
    "htext",
    "grid",
    "ttext",
    "xgrid",
    "notes",
    "refs",
    "enc",
    "words",
]


def cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def table(rows: list[tuple[str, dict]]) -> str:
    lines = ["| file | " + " | ".join(COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for name, r in rows:
        lines.append(f"| {name} | " + " | ".join(cell(r.get(c)) for c in COLS) + " |")
    return "\n".join(lines)


def summary(results: dict) -> list[tuple[str, dict]]:
    """Per format: the mean of each share over the files that have it; counts summed."""
    out = []
    for fmt in ("html", "epub", "docx", "odt"):
        rs = [r for k, r in results.items() if k.startswith(fmt + "/")]
        if not rs:
            continue
        s: dict = {}
        for c in COLS:
            vals = [r[c] for r in rs if r.get(c) is not None]
            if c in ("xgrid", "enc", "words"):
                s[c] = sum(vals)
            else:
                s[c] = round(sum(vals) / len(vals), 3) if vals else None
        out.append((f"**{fmt}** ({len(rs)})", s))
    return out


def note_paths(corpus: Path, notes_dirs: list[Path] | None = None) -> list[Path]:
    """Every truth note: the repository's, then the corpus's local-only ones (one per file)."""
    dirs = notes_dirs if notes_dirs is not None else [REPO_NOTES, local_truth(corpus) / CATEGORY]
    seen: dict[str, Path] = {}
    for d in dirs:
        for p in sorted(d.glob("*/*.yaml")):
            seen.setdefault(f"{p.parent.name}/{p.name}", p)
    return [seen[k] for k in sorted(seen)]


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure text-formats")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--quick", action="store_true", help="only the quick subset (QUICK)")
    p.add_argument("--only", nargs="+", default=[], metavar="NAME", help="only these files")
    p.add_argument("--extractors", metavar="FILE", help="read with this copy of extractors.py")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--dump", action="store_true", help="also write each reader output")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding formats/")
    return p.parse_args(argv)


def run(args: argparse.Namespace, notes_dirs: list[Path] | None = None) -> dict[str, Any]:
    """Score every selected file; returns {file key: scores}. Missing documents are skipped."""
    corpus = corpus_root(args.corpus)
    docs = corpus / "formats"
    ex: ModuleType = load_extractors(args.extractors)
    results: dict[str, Any] = {}
    missing: list[str] = []
    for note_path in note_paths(corpus, notes_dirs):
        note = yaml.safe_load(note_path.read_text(encoding="utf-8"))
        key = note["file"]
        if args.quick and key not in QUICK:
            continue
        if args.only and not any(o in key for o in args.only):
            continue
        path = docs / key
        if not path.exists():
            missing.append(key)
            continue
        fmt = key.split("/")[0]
        t0 = time.perf_counter()
        try:
            md = ex.extract_to_markdown(path)
        except Exception as e:  # a reader that raises is a result, not a crash of the measure
            md = ""
            print(f"  {key}: reader raised {type(e).__name__}: {e}", file=sys.stderr)
        r = score(note, md, path.read_bytes(), fmt)
        r["seconds"] = round(time.perf_counter() - t0, 2)
        results[key] = r
        if args.dump:
            d = outputs_dir(corpus) / f"{CATEGORY}-md" / args.label / fmt
            d.mkdir(parents=True, exist_ok=True)
            (d / (path.name + ".md")).write_text(md, encoding="utf-8")
    if missing:
        print(
            f"  {len(missing)} file(s) not in {docs}: fetch them with "
            f"`python -m evals.ingestion.measure fetch {CATEGORY}`",
            file=sys.stderr,
        )
    return results


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    results = run(args)
    if not results:
        print("nothing scored: no document of the set is in the corpus folder", file=sys.stderr)
        return 1
    out = outputs_dir(corpus_root(args.corpus))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{CATEGORY}-{args.label}.json"
    dest.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    rows = [(k.split("/", 1)[1][:44], r) for k, r in results.items()]
    print(table(rows))
    print()
    print(table(summary(results)))
    print(f"\nwrote {dest}")

    if args.compare:
        base = json.loads((out / f"{CATEGORY}-{args.compare}.json").read_text(encoding="utf-8"))
        print(f"\nchange against {args.compare} (only what moved):")
        for k, r in results.items():
            b = base.get(k)
            if not b:
                continue
            moved = [
                f"{c} {cell(b.get(c))}->{cell(r.get(c))}"
                for c in COLS
                if c != "words" and b.get(c) != r.get(c)
            ]
            if moved:
                print(f"  {k.split('/', 1)[1][:50]}: " + ", ".join(moved))
    return 0
