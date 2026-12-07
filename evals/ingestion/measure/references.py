"""References: the reference parser's entry counts against counts read by hand.

    uv run python -m evals.ingestion.measure references HOME [LABEL] [--citations FILE]

Reads each paper's cached markdown from a scratch data home (`index-home`), the text indexing
cut into passages, and runs the reference parser on it (`ingest.citations.extract_from_markdown`,
the call indexing makes). Truth: `truth/references/counts.yaml`, 50 of the 52 PDFs, counted from
the PDF's text layer and layout, never from the parser.

Per paper: `parsed` entries, the truth's `count`, and whether a list was found. A paper is
*within tolerance* when parsed is the count exactly (a numbered list) or within 2 (an author-year
list, counted by eye). *Recovered*: the sum over papers of the smaller of parsed and count, out
of the truth's total, so a long list cannot make up for a short one. *Over*: entries beyond the
count plus its tolerance (a list that took in text after it, or split entries).

`--citations FILE` parses with another copy of `citations.py` (a `git show HEAD:` copy) on the
same markdown, for a before and after.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from . import home as homes
from .common import TRUTH, corpus_root, outputs_dir

CATEGORY = "references"
TOLERANCE = {"exact": 0, "estimate": 2}


def load_truth() -> dict[str, Any]:
    path = TRUTH / "references" / "counts.yaml"
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(data["papers"])


def load_citations(alt: str | None) -> Any:
    if not alt:
        from doc_assistant.ingest import citations

        return citations
    spec = importlib.util.spec_from_file_location("citations_alt", alt)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {alt}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["citations_alt"] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def score_paper(parsed: int, truth: dict[str, Any] | None) -> dict[str, Any]:
    if truth is None:
        return {"parsed": parsed, "count": None}
    tol = TOLERANCE[truth["kind"]]
    return {
        "parsed": parsed,
        "count": truth["count"],
        "kind": truth["kind"],
        "within": abs(parsed - truth["count"]) <= tol,
        "recovered": min(parsed, truth["count"]),
        "short": max(truth["count"] - tol - parsed, 0),
        "over": max(parsed - truth["count"] - tol, 0),
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure references")
    p.add_argument("home", help="a data home built by `index-home`")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--citations", metavar="FILE", help="parse with this copy of citations.py")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--corpus", metavar="DIR", help="where outputs/ is written")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    citations = load_citations(args.citations)
    truth = load_truth()
    results: dict[str, Any] = {}
    for doc in sorted(homes.documents(Path(args.home)), key=lambda d: d["key"]):
        cache = Path(doc["cache"]) if doc["cache"] else None
        if cache is None or not cache.exists():
            print(f"  no cached text: {doc['filename']}", file=sys.stderr)
            continue
        ex = citations.extract_from_markdown(doc["key"], cache.read_text(encoding="utf-8"))
        r = score_paper(ex.count, truth.get(doc["key"]))
        r["list_found"] = ex.references_section_found
        results[doc["key"]] = r
    return results


def report(results: dict[str, Any]) -> list[str]:
    out = [f"{'paper':34} {'parsed':>6} {'truth':>5} {'kind':8} {'list':>4}"]
    scored = {k: r for k, r in results.items() if r["count"] is not None}
    for k, r in results.items():
        flag = "" if r.get("within", True) else "  <--"
        truth = r["count"] if r["count"] is not None else "-"
        out.append(
            f"{k[:34]:34} {r['parsed']:>6} {truth:>5} {r.get('kind') or '':8} "
            f"{'yes' if r['list_found'] else 'no':>4}{flag}"
        )
    within = sum(r["within"] for r in scored.values())
    got = sum(r["recovered"] for r in scored.values())
    want = sum(r["count"] for r in scored.values())
    out.append("")
    for kind in ("exact", "estimate"):
        part = [r for r in scored.values() if r["kind"] == kind]
        out.append(
            f"{kind}: within tolerance {sum(r['within'] for r in part)} of {len(part)} papers; "
            f"recovered {sum(r['recovered'] for r in part)} of {sum(r['count'] for r in part)}"
        )
    out.append(
        f"all ({len(scored)} papers with a count): within tolerance {within} of {len(scored)}; "
        f"entries recovered {got} of {want} ({got / max(1, want):.3f}); "
        f"short {sum(r['short'] for r in scored.values())}, "
        f"over {sum(r['over'] for r in scored.values())}"
    )
    return out


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    results = run(args)
    if not results:
        print("nothing scored: the home holds no document with cached text", file=sys.stderr)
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
            if k in base and base[k]["parsed"] != r["parsed"]:
                print(f"  {k}: parsed {base[k]['parsed']} -> {r['parsed']} (truth {r['count']})")
    return 0
