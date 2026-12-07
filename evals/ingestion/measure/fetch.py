"""Fetch a document set by its manifest into the corpus folder, checking each file's SHA-256.

    uv run python -m evals.ingestion.measure fetch <set> [--verify-only] [--corpus DIR]

Each manifest in evals/ingestion/corpus/ lists files with a source URL, a licence and the SHA-256
of the bytes the truth was written against. A file already present with the right hash is left
alone; a mismatch is reported, never overwritten. Entries under `pending` have no automated
source (the publisher refuses scripts) and are listed for saving by hand.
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
SET_DIRS = {"text-formats": "formats"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(name: str) -> dict[str, Any]:
    path = MANIFESTS / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in MANIFESTS.glob("*.yaml")))
        raise SystemExit(f"no manifest {path.name}; known sets: {known}")
    manifest: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return manifest


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure fetch")
    p.add_argument("set", choices=sorted(SET_DIRS))
    p.add_argument("--verify-only", action="store_true", help="check what is there, fetch nothing")
    p.add_argument("--corpus", metavar="DIR")
    args = p.parse_args(argv)

    manifest = load_manifest(args.set)
    root = corpus_root(args.corpus) / SET_DIRS[args.set]
    agent = str(manifest.get("user_agent") or "provenote-eval")
    ok = fetched = bad = absent = 0
    for entry in manifest["files"]:
        dest = root / entry["file"]
        if dest.exists():
            if sha256(dest) == entry["sha256"]:
                ok += 1
            else:
                bad += 1
                print(f"  hash differs (left as is): {entry['file']}")
            continue
        if args.verify_only:
            absent += 1
            print(f"  absent: {entry['file']}")
            continue
        req = urllib.request.Request(entry["url"], headers={"User-Agent": agent})  # nosec B310
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # nosec B310 - URLs from the manifest
                data = resp.read()
        except OSError as e:
            absent += 1
            print(f"  failed: {entry['file']}: {e}")
            continue
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            bad += 1
            print(f"  fetched bytes differ from the pinned hash (not saved): {entry['file']}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        fetched += 1
    for entry in manifest.get("pending") or []:
        if not (root / entry["file"]).exists():
            print(f"  save by hand: {entry['file']} from {entry['url']}")
    print(f"{args.set}: {ok} present, {fetched} fetched, {bad} differ, {absent} missing ({root})")
    return 1 if bad or absent else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
