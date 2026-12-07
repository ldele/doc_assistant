"""Fetch a document set by its manifest into the corpus folder, checking each file's SHA-256.

    uv run python -m evals.ingestion.measure fetch SET [--verify-only] [--corpus DIR]

SET is text-formats, pdf or jats.

Each manifest (evals/ingestion/corpus/, and tests/eval/corpus_manifest.yaml for the PDF set's
arXiv papers) lists files with a source URL, a licence and the SHA-256 of the bytes the truth was
written against. A file already present with the right hash is left
alone; a mismatch is reported, never overwritten. Entries under `pending` have no automated
source (the publisher refuses scripts) and are listed for saving by hand, as is a PDF whose
`status` says so.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from .common import MANIFESTS, corpus_root

#: Where each set's documents sit inside the corpus folder.
SET_DIRS = {"text-formats": "formats", "pdf": "pdf", "jats": "jats"}

#: The eval and demo collections' arXiv papers: the other part of the PDF set.
EVAL_MANIFEST = MANIFESTS.parents[2] / "tests" / "eval" / "corpus_manifest.yaml"

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"no manifest {path}")
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def load_manifest(name: str) -> dict[str, Any]:
    return _yaml(MANIFESTS / f"{name}.yaml")


def entries(name: str) -> tuple[list[dict[str, Any]], str]:
    """A set's files (`file`, `url`, `sha256`, `by_hand`) and its user agent."""
    if name == "text-formats":
        m = load_manifest("text-formats")
        out = [{**f, "by_hand": False} for f in m["files"]]
        out += [{**f, "sha256": None, "by_hand": True} for f in m.get("pending") or []]
        return out, str(m.get("user_agent") or "provenote-eval")
    unseen = load_manifest("pdf-unseen")
    agent = str(unseen.get("user_agent") or "provenote-eval")
    if name == "jats":
        out = [
            {
                "file": f"{Path(f['file']).name[:3]}_{f['pmcid']}.xml",
                "url": EUROPE_PMC.format(f["pmcid"]),
                "sha256": f["jats_sha256"],
                "by_hand": False,
            }
            for f in unseen["files"]
            if f.get("pmcid")
        ]
        return out, agent
    arxiv = [
        {"file": f"eval/{d['filename']}", "url": d["url"], "sha256": d.get("sha256")}
        for d in _yaml(EVAL_MANIFEST)["documents"]
    ]
    out = [{**f, "by_hand": False} for f in arxiv]
    out += [{**f, "by_hand": "save by hand" in str(f.get("status", ""))} for f in unseen["files"]]
    return out, agent


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure fetch")
    p.add_argument("set", choices=sorted(SET_DIRS))
    p.add_argument("--verify-only", action="store_true", help="check what is there, fetch nothing")
    p.add_argument("--corpus", metavar="DIR")
    args = p.parse_args(argv)

    files, agent = entries(args.set)
    root = corpus_root(args.corpus) / SET_DIRS[args.set]
    ok = fetched = bad = absent = 0
    for entry in files:
        dest = root / entry["file"]
        if dest.exists():
            if entry["sha256"] is None or sha256(dest) == entry["sha256"]:
                ok += 1
            else:
                bad += 1
                print(f"  hash differs (left as is): {entry['file']}")
            continue
        if entry["by_hand"]:
            print(f"  save by hand: {entry['file']} from {entry['url']}")
            continue
        if args.verify_only:
            absent += 1
            print(f"  absent: {entry['file']}")
            continue
        req = urllib.request.Request(entry["url"], headers={"User-Agent": agent})  # nosec B310
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310 - manifest URLs
                data = resp.read()
        except OSError as e:
            absent += 1
            print(f"  failed: {entry['file']}: {e}")
            continue
        if entry["sha256"] and hashlib.sha256(data).hexdigest() != entry["sha256"]:
            bad += 1
            print(f"  fetched bytes differ from the pinned hash (not saved): {entry['file']}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        fetched += 1
    print(f"{args.set}: {ok} present, {fetched} fetched, {bad} differ, {absent} missing ({root})")
    return 1 if bad or absent else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
