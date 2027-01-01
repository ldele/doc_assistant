"""Marked reference lists: what the reader of a place gives, against counts read by hand (ADR-077).

    uv run python -m evals.ingestion.measure marked-lists HOME [LABEL]

A person marks a list by pressing its first and its last entry. Nobody presses 50 papers for a
measure, so the presses are made from the list the reference parser found: the places on the
pages where its first and its last entry open. The list is then read back from the page alone
(`ingest.marked_list`), in as many columns as the app itself sees, and its count is held against
the truth of `references` (`truth/references/counts.yaml`), with the same tolerance.

*Stopped early*: the same list marked again from its first entry to one a quarter, half and three
quarters down it. The reading must be the beginning of the whole one, entry for entry: an entry
pressed as the last can have others below it.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from . import home as homes
from .common import corpus_root, outputs_dir
from .references import load_truth, score_paper

CATEGORY = "marked-lists"
#: An entry's opening letters: enough to find a list's ends; and more, to tell an entry from
#: another by the same authors in the middle of it.
OPENING, OPENING_INSIDE = 24, 60
#: Papers read at once. A quarter of a common computer's processors.
AT_ONCE = 6


def _opening(text: str, length: int) -> str:
    from doc_assistant.ingest.record import letters

    return re.sub(r"^\d+", "", letters(text))[:length]


def _places(
    pages: Any, words: str, among: Iterable[int], columns: int, length: int = OPENING
) -> list[Any]:
    """Where an entry that opens with ``words`` stands."""
    from doc_assistant.ingest import marked_list as m

    wanted, out = _opening(words, length), []
    for n in among:
        rows = m.page_rows(pages, n, columns)
        for i, row in enumerate(rows):
            here = _opening(" ".join(r.text for r in rows[i : i + 3]), length)
            # The line itself must open it: one of numbers only, above it, would pass for it.
            if _opening(row.text, length) and len(here) >= 12 and wanted.startswith(here):
                out.append(m._press_on(row, pages.size(n)))
    return out


def _read(job: tuple[str, str, str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    from doc_assistant.ingest import citations
    from doc_assistant.ingest import marked_list as m

    key, pdf, cache, truth = job
    text = Path(cache).read_text(encoding="utf-8")
    stored = [c.raw_text for c in citations.extract_from_markdown(key, text).citations]
    out = {**score_paper(0, truth), "stored": len(stored), "early": [], "why": None}
    with m.open_pages(Path(pdf)) as pages:
        among = range(max(1, pages.count // 3), pages.count + 1)
        ends = None
        for columns in (1, 2, 3):
            a = _places(pages, stored[0], among, columns)
            z = _places(pages, stored[-1], among, columns)
            if a and z:
                first = next(p for p in a if p.page == a[-1].page)
                if columns == m.guess_columns(pages, first.page) or ends is None:
                    ends = (first, z[-1])
        if ends is None:
            return key, {**out, "why": "the entries' own words were not found on the pages"}
        columns = m.guess_columns(pages, ends[0].page)
        try:
            whole = [c.raw_text for c in m.read_marked(pages, *ends, columns).citations]
            out |= score_paper(len(whole), truth)
            for share in (1, 2, 3):
                k = len(whole) * share // 4
                span = range(ends[0].page, ends[1].page + 1)
                at = _places(pages, whole[k], span, columns, OPENING_INSIDE)
                if at:
                    part = m.read_marked(pages, ends[0], at[0], columns).citations
                    out["early"].append([c.raw_text for c in part] == whole[: k + 1])
        except m.MarkError as e:
            out["why"] = str(e)
    return key, out


def run(home: Path, corpus: Path) -> dict[str, Any]:
    truth = load_truth()
    jobs = [
        (
            doc["key"],
            str(corpus / "pdf" / truth[doc["key"]]["file"]),
            doc["cache"],
            truth[doc["key"]],
        )
        for doc in sorted(homes.documents(home), key=lambda d: str(d["key"]))
        if doc["key"] in truth and doc["cache"]
    ]
    with ProcessPoolExecutor(AT_ONCE) as pool:
        return dict(pool.map(_read, jobs))


def report(results: dict[str, Any]) -> list[str]:
    out = [f"{'paper':34} {'marked':>6} {'truth':>5} {'parser':>6} {'kind':8} stopped early"]
    for key, r in results.items():
        early = f"{sum(r['early'])} of {len(r['early'])}"
        flag = "" if r["within"] and all(r["early"]) and r["early"] else "  <--"
        out.append(
            f"{key[:34]:34} {r['parsed']:>6} {r['count']:>5} {r['stored']:>6} {r['kind']:8} "
            f"{early}{flag} {r['why'] or ''}".rstrip()
        )
    got, want = (sum(r[k] for r in results.values()) for k in ("recovered", "count"))
    early = [e for r in results.values() for e in r["early"]]
    out += [
        "",
        f"within tolerance {sum(r['within'] for r in results.values())} of {len(results)}; "
        f"entries recovered {got} of {want}; over {sum(r['over'] for r in results.values())}",
        f"stopped early: {sum(early)} of {len(early)} readings are the beginning of the whole one",
    ]
    return out


def main(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure marked-lists")
    p.add_argument("home", help="a data home built by `index-home`")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--corpus", metavar="DIR", help="where the PDFs are, and outputs/ is written")
    args = p.parse_args(argv)
    started = time.perf_counter()
    corpus = corpus_root(args.corpus)
    results = run(Path(args.home), corpus)
    if not results:
        print("nothing scored: the home holds no document with a counted list")
        return 1
    out = outputs_dir(corpus)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{CATEGORY}-{args.label}.json"
    dest.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(report(results)))
    print(f"\n{len(results)} papers in {time.perf_counter() - started:.0f} s; wrote {dest}")
    return 0
