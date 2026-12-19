"""Passages: does a question still find the passage that holds its answer, once the text is cut?

    uv run python -m evals.ingestion.measure passages HOME [LABEL] [--compare LABEL]

Retrieval only: the app's own hybrid search and rerank (`pipeline.RAGPipeline.retrieve`, top
`TOP_K` passages, query expansion off), on a scratch home that the app indexed (`index-home
--wide-docx`). No answer model runs, so a run costs no model call and repeats exactly (the
cross-encoder can break a tie differently on another machine). The passages returned are the
parents, the text the answer would receive.

Per case: *value in the prompt* when every expected string is in the returned passages (case
ignored, as the harness's `contains_all`); *rank*, the first passage that holds them all on its
own (none when they are spread or absent); *source*, whether an expected document is among the
returned passages (bidirectional substring on the file name, the harness's rule). Also the
*longest passage* the chunker makes from the home's cached texts, what the cut bounds: the longer
of a parent (what the answer reads) and an embedded piece (what is searched, with any caption and
header put in front of it, ADR-072 point 5), and the longest passage returned to any case.

Cases: the 9 long-table cases (`truth/passages/long-tables.yaml`, values in a long table's later
rows), and the 18 public cases with the one table case (`tests/eval/cases.public.yaml`,
`cases.tables.yaml`) as the control that must not move.

The probe runs in a child process with `DOC_DATA_DIR=HOME`: the app reads its data folder when
`doc_assistant.config` is first imported, so the parent process (which may have imported it for
another measure) could otherwise search the repository's `data/`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess  # nosec B404 - runs this module as the probe, fixed arguments
import sys
import time
from pathlib import Path
from typing import Any

from .common import REPO, TRUTH, corpus_root, outputs_dir, pin_utf8_stdout

CATEGORY = "passages"
CASE_SETS = {
    "long-tables": TRUTH / "passages" / "long-tables.yaml",
    "public": REPO / "tests" / "eval" / "cases.public.yaml",
    "tables": REPO / "tests" / "eval" / "cases.tables.yaml",
}


def judge(expected: list[str], citations: list[str], passages: list[tuple[str, str]]) -> dict:
    """Score one case's returned passages, each `(file name, text)`, in rank order."""
    needles = [s.lower() for s in expected]
    texts = [t.lower() for _, t in passages]
    joined = "\n".join(texts)
    rank = next(
        (i + 1 for i, t in enumerate(texts) if needles and all(n in t for n in needles)), None
    )
    names = [f for f, _ in passages if f]
    return {
        "in_prompt": bool(needles) and all(n in joined for n in needles),
        "rank": rank,
        "source": any(c in f or f in c for c in citations for f in names) if citations else None,
        "missing": [s for s, n in zip(expected, needles, strict=True) if n not in joined],
    }


# ---------------------------------------------------------------- the probe (child process)


def probe(home: Path, out: Path) -> None:
    """Retrieve every case on the home; write the per-case judgements and the longest passage."""
    import sqlite3

    from doc_assistant.answer.pipeline import RAGPipeline
    from doc_assistant.config import DATA_PATH, TOP_K
    from doc_assistant.eval import load_cases_yaml
    from doc_assistant.ingest.chunking import build_parent_child_chunks

    if DATA_PATH.resolve() != home.resolve():
        raise SystemExit(f"the probe reads {DATA_PATH}, not {home}: refusing")
    db = sqlite3.connect(f"file:{(home / 'library.db').as_posix()}?mode=ro", uri=True)
    longest = 0
    for (cache,) in db.execute("select source_cache from documents"):
        if cache and Path(cache).exists():
            chunks = build_parent_child_chunks(Path(cache).read_text(encoding="utf-8"), {})
            lengths = [
                max(len(c.metadata.get("parent_text") or ""), len(c.page_content)) for c in chunks
            ]
            longest = max([longest, *lengths])
    pipeline = RAGPipeline()
    cases: dict[str, Any] = {}
    returned = 0
    for set_name, path in CASE_SETS.items():
        for case in load_cases_yaml(path):
            docs = pipeline.retrieve(case.query, top_k=TOP_K)
            passages = [(str(d.metadata.get("filename") or ""), d.page_content) for d in docs]
            returned = max([returned, *(len(t) for _, t in passages)])
            r = judge(case.expected_substrings, case.expected_citations, passages)
            cases[case.id] = {"set": set_name, **r}
    out.write_text(
        json.dumps(
            {
                "top_k": TOP_K,
                "longest_passage": longest,
                "longest_returned": returned,
                "cases": cases,
            },
            indent=1,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------- the runner


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure passages")
    p.add_argument("home", help="a data home built by `index-home --wide-docx`")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--corpus", metavar="DIR", help="where outputs/ is written")
    return p.parse_args(argv)


def report(run: dict[str, Any]) -> list[str]:
    cases = run["cases"]
    out = [f"{'case':36} {'set':12} {'in prompt':>9} {'rank':>4} {'source':>6}  missing"]
    for cid, r in cases.items():
        out.append(
            f"{cid[:36]:36} {r['set']:12} {'yes' if r['in_prompt'] else 'no':>9} "
            f"{r['rank'] or '-':>4} {str(r['source'])[:6]:>6}  {', '.join(r['missing'])[:40]}"
        )
    out.append("")
    for label, sets in (
        ("long-table cases", {"long-tables"}),
        ("public and table", {"public", "tables"}),
    ):
        part = [r for r in cases.values() if r["set"] in sets]
        out.append(
            f"{label} ({len(part)}): value in the prompt {sum(r['in_prompt'] for r in part)}, "
            f"at rank 1 {sum(r['rank'] == 1 for r in part)}, source found "
            f"{sum(bool(r['source']) for r in part)}"
        )
    out.append(
        f"longest passage: {run['longest_passage']:,} characters made, "
        f"{run.get('longest_returned', 0):,} returned to a case; top_k {run['top_k']}"
    )
    return out


def main(argv: list[str]) -> int:
    if argv[:1] == ["--probe"]:
        pin_utf8_stdout()
        probe(Path(argv[1]), Path(argv[2]))
        return 0
    from .home import check_home

    args = parse_args(argv)
    home = check_home(Path(args.home))
    if not (home / "library.db").exists():
        print(f"no library at {home}: build one with `index-home {home} --wide-docx`")
        return 1
    out_dir = outputs_dir(corpus_root(args.corpus))
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{CATEGORY}-{args.label}.json"
    env = {
        **os.environ,
        "DOC_DATA_DIR": str(home),
        "PYTHONPATH": str(REPO / "src"),
        "USE_MULTI_QUERY": "false",
        "HF_HUB_OFFLINE": "1",
        "LLM_PROVIDER": "ollama",
        # A blank, not a key: retrieval makes no model call, and none may bill the API.
        "ANTHROPIC_API_KEY": "disabled-for-measure",  # pragma: allowlist secret
    }
    t0 = time.perf_counter()
    done = subprocess.run(  # nosec B603 - this module as the probe, no user input in arguments
        [
            sys.executable,
            "-m",
            "evals.ingestion.measure.passages",
            "--probe",
            str(home),
            str(dest),
        ],
        env=env,
        cwd=REPO,
        check=False,
    )
    if done.returncode != 0:
        return done.returncode
    run = json.loads(dest.read_text(encoding="utf-8"))
    print("\n".join(report(run)))
    print(f"\n{len(run['cases'])} cases in {time.perf_counter() - t0:.0f} s; wrote {dest}")
    if args.compare:
        base = json.loads(
            (out_dir / f"{CATEGORY}-{args.compare}.json").read_text(encoding="utf-8")
        )
        print(f"\nchange against {args.compare} (only what moved):")
        for cid, r in run["cases"].items():
            b = base["cases"].get(cid)
            if b and (b["in_prompt"], b["rank"]) != (r["in_prompt"], r["rank"]):
                print(
                    f"  {cid}: in prompt {b['in_prompt']}->{r['in_prompt']}, "
                    f"rank {b['rank']}->{r['rank']}"
                )
        print(f"  longest passage {base['longest_passage']} -> {run['longest_passage']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
