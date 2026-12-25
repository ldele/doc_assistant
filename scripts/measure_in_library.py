"""Measure *is it in my library?* on questions whose answer is known. Retrieval only, $0.

Runs `read_surface.in_library.judge` over ``tests/eval/in_library_questions.yaml`` and counts its
three outcomes per kind of question. The errors that matter: ``not_found`` where the library holds
the subject, and ``found`` where it does not. It refuses nothing and calls no language model.

    DOC_DATA_DIR=<the public papers> uv run --no-sync python -m scripts.measure_in_library \\
        --half choose --found local/found.json

``--half`` keeps the two halves apart: a rule is chosen on ``choose``, and ``test`` is read once.
``--papers N`` asks each question of a library of N papers, its own among them for a question a
paper answers. In a small library ordinary words are missing too, which is where the words signal
is weakest. ``--found`` keeps what retrieval found for all the questions, so another rule is
measured without searching again; use another file for another N.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml

QUESTIONS = Path(__file__).resolve().parents[1] / "tests" / "eval" / "in_library_questions.yaml"
OUTCOMES = ("found", "little", "not_found")
_SEED = 4


def load_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    """Every question, checked: an id once, a known truth and a half."""
    questions: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError(f"{path.name}: an id is used twice")
    for q in questions:
        known = q["truth"] in ("present", "partly", "absent") and q["half"] in ("choose", "test")
        if not known:
            raise ValueError(f"{path.name}: {q['id']} has no known truth or half")
    return questions


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% Wilson interval of ``k`` in ``n``; honest at 0 and at ``n``, unlike a bootstrap."""
    if n == 0:
        return (0.0, 1.0)
    z = 1.96
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def is_wrong(truth: str, outcome: str) -> bool:
    """The two errors: *not found* of what is there, *found* of what is not."""
    return outcome == ("found" if truth == "absent" else "not_found")


def small_library(
    questions: list[dict[str, Any]], papers: dict[str, str], size: int
) -> dict[str, list[str]]:
    """Question id to the ``doc_hash`` values of its library of ``size`` papers. ``papers`` is
    name to hash. A partly covered question is left out: nobody wrote which papers cover it."""
    first, others = random.Random(_SEED), random.Random(_SEED + 1)  # nosec B311 -- a seeded draw
    names = sorted(papers)
    out: dict[str, list[str]] = {}
    for q in questions:
        if q["truth"] == "partly":
            continue
        if q["truth"] == "present":
            paper = str(q["evidence"]).replace(",", " ").split()[0]
        else:
            paper = first.choice(names)
        rest = others.sample([n for n in names if n != paper], size - 1)
        out[q["id"]] = [papers[n] for n in (paper, *rest)]
    return out


def search_all(rag: Any, questions: list[dict[str, Any]], *, size: int | None) -> dict[str, Any]:
    """What retrieval finds for every question, and how long it took."""
    scopes: dict[str, list[str]] = {}
    if size is not None:
        page = rag.db.get(include=["metadatas"])["metadatas"]
        papers = {Path(m["filename"]).stem: m["doc_hash"] for m in page}
        scopes = small_library(questions, papers, size)
    rag.retrieve_with_scores("warm up")
    out: dict[str, Any] = {}
    for q in questions:
        if size is not None and q["id"] not in scopes:
            continue
        scope = frozenset(scopes[q["id"]]) if size is not None else None
        started = time.perf_counter()
        found = rag.retrieve_with_scores(q["query"], scope=scope)
        out[q["id"]] = {
            "seconds": time.perf_counter() - started,
            "scope": sorted(scope) if scope else None,
            "found": [[float(s), d.metadata.get("filename"), d.page_content] for d, s in found],
        }
    return out


def run(rag: Any, questions: list[dict[str, Any]], found: dict[str, Any]) -> list[dict[str, Any]]:
    """The outcome of every question that was searched."""
    from langchain_core.documents import Document

    from doc_assistant.read_surface.in_library import judge

    rows = []
    for q in questions:
        if q["id"] not in found:
            continue
        kept = found[q["id"]]
        passages = [(Document(page_content=t, metadata={}), s) for s, _, t in kept["found"]]
        scope = frozenset(kept["scope"]) if kept["scope"] else None
        started = time.perf_counter()
        verdict = judge(q["query"], passages, rag.library_holds, scope=scope)
        rows.append(
            {
                **q,
                "outcome": verdict.outcome,
                "missing": verdict.missing,
                "best": passages[0][1] if passages else None,
                "nearest": kept["found"][0][1] if passages else None,
                "judge_ms": (time.perf_counter() - started) * 1000,
            }
        )
    return rows


def report(rows: list[dict[str, Any]]) -> str:
    """The table, then each error by name."""
    groups: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for r in rows:
        groups[(r["truth"], r["group"], r["kind"])][r["outcome"]] += 1
    lines = ["| The library holds it | Kind | n | Found | Little | Not found |"]
    lines.append("|---|---|---|---|---|---|")
    for (truth, group, kind), c in groups.items():
        cells = " | ".join(str(c[o]) for o in OUTCOMES)
        lines.append(f"| {truth} | {group}, {kind} | {sum(c.values())} | {cells} |")
    for truth in ("present", "partly", "absent"):
        of = [r for r in rows if r["truth"] == truth]
        if not of:
            continue
        wrong = [r for r in of if is_wrong(truth, r["outcome"])]
        low, high = wilson(len(wrong), len(of))
        error = "found" if truth == "absent" else "not found"
        lines.append(
            f"\n{truth}: wrongly {error} {len(wrong)} of {len(of)}, "
            f"95% interval {low:.0%} to {high:.0%}."
        )
        lines += [f"- {r['id']} ({r['best']:.3f}) {r['query']}" for r in wrong]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--half", choices=("choose", "test"), required=True)
    parser.add_argument("--papers", type=int, help="ask a library of this many papers")
    parser.add_argument("--found", type=Path, help="read what was found, or write it when absent")
    parser.add_argument("--out", type=Path, help="write every row as JSON")
    args = parser.parse_args()

    from doc_assistant.answer.pipeline import RAGPipeline

    questions = load_questions()
    rag = RAGPipeline()
    if args.found is not None and args.found.exists():
        found = json.loads(args.found.read_text(encoding="utf-8"))
    else:
        found = search_all(rag, questions, size=args.papers)
        if args.found is not None:
            args.found.write_text(json.dumps(found), encoding="utf-8")
    rows = run(rag, [q for q in questions if q["half"] == args.half], found)
    print(report(rows))
    print(f"\nThe rule itself: {max(r['judge_ms'] for r in rows):.1f} ms at most.")
    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
