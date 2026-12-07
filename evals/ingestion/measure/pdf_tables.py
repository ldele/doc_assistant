"""PDF tables: the table finder scored against hand truth and the publishers' XML.

    uv run python -m evals.ingestion.measure pdf-tables [LABEL] [--quick] [--compare LABEL]

The finder runs exactly as indexing runs it (`ingest.tables.find_tables`, gated: a page is read
when it sets a table caption, or when its first table carries on one from the page before). A
table it keeps goes into the passages; a table it finds but doubts (`uncertain`) is left out and
reported in the extraction record. Three measures, each on its own truth:

**Pieces** (`truth/pdf-tables/unseen.yaml`, 24 papers, written before any finder ran on them).
A piece is one table on one page: a table carried over three pages is three pieces. Per paper:
`truth` pieces; `found`, pieces on a truth page that the finder boxed (kept or doubted), at most
the truth's count on that page; `kept`, the same counting only kept tables; `extra`, boxes beyond
the truth's count on a truth page; `false`, kept tables on a page the truth says holds none (the
truth read every page that mentions "table"); `lonely`, table captions that owned no table.

**Cells in the right column** (15 of those papers, one small table each, cells as a reader sees
them: `tests/fixtures/tables/grids.json`, which the finder's unit test replays on recorded pages).
Each truth body row takes the found row that places most of its cells at their own column index,
and the kept table on the grid's page that places most is scored: ADR-071's definition, the same
as the unit test's, here on the whole PDF in indexing mode. `anywhere` counts body cells found in
that table at any place. Cells compare after `norm` (NFKC; the dash family made one dash; spaces
and commas removed).

**Cells against the XML** (`fetch jats`, the 18 journal papers). Each kept table goes to the XML
table it shares the most cells with, so a table split over pages is scored as one; an XML table
is found when its tables hold at least half its cells (`jats.FOUND_RECALL`). Cell recall and
precision over all XML tables; `stray`, kept tables sharing no cell with any XML table; shape,
rows by columns against the XML's (column spans counted), for tables found in one piece. The XML
is the publisher's, so it is blind, but it is not the page: table notes and an eLife table's
online-only supplements are in it, which caps recall below 1.

`truth/pdf-tables/eval-pages.yaml` (15 eval papers, pages chosen from the finder's own output,
so not blind) is scored as pieces and reported apart.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from . import jats
from .common import REPO, TRUTH, corpus_root, outputs_dir

CATEGORY = "pdf-tables"
TRUTH_DIR = TRUTH / "pdf-tables"
#: The cell grids, committed once with the finder's unit test (ADR-071, idea 5).
GRIDS = REPO / "tests" / "fixtures" / "tables" / "grids.json"

#: One paper per table style and failure kind of the full set, for a run in seconds: a ruled
#: two-page table (U01), the eLife appendix of 40 pieces (U05), a gridded table (V01), rules under
#: every row (V06), ruled across only (V11), a sideways table (V08); of the eval pages, four
#: tables on one page (mpnn) and a "Table N shows" sentence with no table (resnet).
QUICK = ("U01", "U05", "V01", "V06", "V08", "V11", "mpnn_gilmer_2017", "resnet_he_2015")

_DASHES = "[" + "".join(chr(c) for c in range(0x2010, 0x2016)) + chr(0x2212) + "]"


def norm(cell: str) -> str:
    """The truth's cell form: NFKC, the dash family as `-`, spaces and commas removed."""
    s = unicodedata.normalize("NFKC", cell.replace("\\|", "|"))
    s = re.sub(_DASHES, "-", s)
    return re.sub(r"[\s,]", "", s)


def load_truth(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((TRUTH_DIR / name).read_text(encoding="utf-8"))
    return dict(data["papers"])


# ---------------------------------------------------------------- the finder


def load_finder(table_rules: str | None) -> Any:
    """`ingest.tables.find_tables`, reading with another copy of `table_rules.py` when given."""
    if table_rules:
        spec = importlib.util.spec_from_file_location(
            "doc_assistant.ingest.table_rules", table_rules
        )
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load {table_rules}")
        alt = importlib.util.module_from_spec(spec)
        sys.modules["doc_assistant.ingest.table_rules"] = alt
        spec.loader.exec_module(alt)
        import doc_assistant.ingest as pkg

        pkg.table_rules = alt  # type: ignore[attr-defined]
    from doc_assistant.ingest.tables import find_tables

    return find_tables


def read_pdf(find_tables: Any, pdf: Path) -> dict[str, Any]:
    """What the finder made of one PDF, as plain data."""
    f = find_tables(str(pdf))
    return {
        "pages_read": list(f.pages_read),
        "tables": [{"page": t.page, "rows": t.rows} for t in f.tables],
        "uncertain": [u["page"] for u in f.uncertain],
        "lonely": [c["page"] for c in f.captions_without_table],
    }


# ---------------------------------------------------------------- scorers


def score_pieces(
    truth: dict[int, int], found: dict[str, Any], whole_paper: bool = True
) -> dict[str, int]:
    """Pieces per page against the truth's count. With `whole_paper`, a page the truth does not
    list holds no table; without (truth on chosen pages), only the listed pages are scored."""

    def on(pages: list[int]) -> list[int]:
        return pages if whole_paper else [n for n in pages if n in truth]

    kept = Counter(on([t["page"] for t in found["tables"]]))
    doubted = Counter(on(found["uncertain"]))
    r = Counter(truth=sum(truth.values()), uncertain=sum(doubted.values()))
    for page, want in truth.items():
        boxed = kept[page] + doubted[page]
        r["found"] += min(boxed, want)
        r["kept"] += min(kept[page], want)
        r["extra"] += max(boxed - want, 0)
    r["false"] = sum(n for page, n in kept.items() if page not in truth)
    r["lonely"] = len(on(found["lonely"]))
    return dict(r)


def _cells(rows: list[list[str]]) -> Counter[str]:
    return Counter(n for row in rows for c in row if (n := norm(c)))


def placed(rows: list[list[str]], header: int, want: list[list[str]]) -> int:
    """Truth body cells in the right column: each truth row takes the found row that places most
    of its cells at their own column index. The definition of `test_table_fixtures._placed`."""
    found = [[norm(c) for c in r] for r in rows]
    total = 0
    for w in want[header:]:
        target = [norm(c) for c in w]
        total += max(
            (
                sum(1 for i, c in enumerate(target) if c and i < len(r) and r[i] == c)
                for r in found
            ),
            default=0,
        )
    return total


def score_grid(grid: dict[str, Any], found: dict[str, Any]) -> dict[str, int]:
    """Body cells placed by the kept table on the grid's page that places the most."""
    body = grid["rows"][grid["header_rows"] :]
    want = _cells(body)
    r = {"cells": sum(want.values()), "right": 0, "anywhere": 0}
    candidates = [t["rows"] for t in found["tables"] if t["page"] == grid["page"]]
    if not candidates:
        return r
    best = max(candidates, key=lambda t: placed(t, grid["header_rows"], grid["rows"]))
    r["right"] = placed(best, grid["header_rows"], grid["rows"])
    r["anywhere"] = sum((_cells(best) & want).values())
    return r


def score_xml(xml: Path, found: dict[str, Any]) -> dict[str, Any]:
    """Kept tables against the publisher's tables: found, cells recall and precision, shape."""
    _, xtabs, _ = jats.xml_items(xml)
    assigned: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(xtabs))}
    r: Counter[str] = Counter(xml_tables=len(xtabs))
    for t in found["tables"]:
        cells = Counter(n for row in t["rows"] for c in row if (n := jats.norm_cell(c)))
        piece = {"cells": cells, "shape": (len(t["rows"]), max(len(x) for x in t["rows"]))}
        scores = [jats.overlap(cells, x["cells"]) for x in xtabs]
        if not scores or max(scores) == 0:
            r["stray"] += 1
            continue
        assigned[scores.index(max(scores))].append(piece)
    for i, x in enumerate(xtabs):
        got: Counter[str] = Counter()
        for p in assigned[i]:
            got += p["cells"]
        hit = jats.overlap(got, x["cells"])
        total = sum(x["cells"].values())
        found_it = hit / max(1, total) >= jats.FOUND_RECALL
        r["xml_found"] += found_it
        r["xml_cells"] += total
        r["kept_cells"] += sum(got.values())
        r["cells_hit"] += hit
        if found_it and len(assigned[i]) == 1:
            r["shape_n"] += 1
            r["shape_ok"] += assigned[i][0]["shape"] == tuple(x["shape"])
    return dict(r)


# ---------------------------------------------------------------- the run


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure pdf-tables")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--quick", action="store_true", help="only the quick subset (QUICK)")
    p.add_argument("--only", nargs="+", default=[], metavar="KEY", help="only these papers")
    p.add_argument("--table-rules", metavar="FILE", help="find with this copy of table_rules.py")
    p.add_argument("--compare", metavar="LABEL", help="print what moved against an earlier run")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding pdf/ and jats/")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Score every selected paper; {paper key: {set, seconds, pieces, grid?, xml?}}."""
    corpus = corpus_root(args.corpus)
    find_tables = load_finder(args.table_rules)
    xml = jats.papers(corpus / "jats")
    sets = {"unseen": load_truth("unseen.yaml"), "eval-pages": load_truth("eval-pages.yaml")}
    grids = json.loads(GRIDS.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    for set_name, papers in sets.items():
        for key, truth in papers.items():
            if args.quick and key not in QUICK:
                continue
            if args.only and key not in args.only:
                continue
            pdf = corpus / "pdf" / truth["file"]
            if not pdf.exists():
                print(f"  absent: {truth['file']}", file=sys.stderr)
                continue
            t0 = time.perf_counter()
            found = read_pdf(find_tables, pdf)
            r: dict[str, Any] = {"set": set_name, "kind": truth.get("kind")}
            r["pieces"] = score_pieces(truth["pieces"], found, set_name == "unseen")
            if set_name == "unseen" and key in grids:
                r["grid"] = score_grid(grids[key], found)
            if key in xml:
                r["xml"] = score_xml(xml[key], found)
            r["seconds"] = round(time.perf_counter() - t0, 2)
            results[key] = r
    return results


def totals(results: dict[str, Any], part: str, keys: list[str]) -> Counter[str]:
    t: Counter[str] = Counter()
    for k in keys:
        t.update(results[k].get(part, {}))
    return t


def _ratio(a: int, b: int) -> str:
    return f"{a / b:.2f}" if b else "-"


def report(results: dict[str, Any]) -> list[str]:
    out = [
        f"{'paper':14} {'truth':>5} {'found':>5} {'kept':>4} {'doubt':>5} {'extra':>5} "
        f"{'false':>5} {'lonely':>6} | {'grid right':>10} | {'xml tables':>10} "
        f"{'cell R':>6} {'cell P':>6}"
    ]
    for k, r in results.items():
        p, g, x = r["pieces"], r.get("grid"), r.get("xml")
        grid = f"{g['right']}/{g['cells']}" if g else "-"
        tabs = f"{x['xml_found']}/{x['xml_tables']}" if x else "-"
        cr = _ratio(x["cells_hit"], x["xml_cells"]) if x else "-"
        cp = _ratio(x["cells_hit"], x["kept_cells"]) if x else "-"
        out.append(
            f"{k[:14]:14} {p['truth']:>5} {p['found']:>5} {p['kept']:>4} {p['uncertain']:>5} "
            f"{p['extra']:>5} {p['false']:>5} {p['lonely']:>6} | {grid:>10} | {tabs:>10} "
            f"{cr:>6} {cp:>6}"
        )
    out.append("")
    for set_name in ("unseen", "eval-pages"):
        keys = [k for k, r in results.items() if r["set"] == set_name]
        if not keys:
            continue
        p = totals(results, "pieces", keys)
        out.append(
            f"{set_name} ({len(keys)} papers): pieces found {p['found']} of {p['truth']} "
            f"({_ratio(p['found'], p['truth'])}), kept {p['kept']} "
            f"({_ratio(p['kept'], p['truth'])}); "
            f"doubted {p['uncertain']}, extra {p['extra']}, false {p['false']}, lonely captions "
            f"{p['lonely']}"
        )
        no_u05 = [k for k in keys if k != "U05"]
        if len(no_u05) < len(keys):
            q = totals(results, "pieces", no_u05)
            out.append(
                f"  without U05's 40-piece appendix: found {q['found']} of {q['truth']} "
                f"({_ratio(q['found'], q['truth'])}), kept {q['kept']}"
            )
    gkeys = [k for k, r in results.items() if "grid" in r]
    if gkeys:
        g = totals(results, "grid", gkeys)
        out.append(
            f"grids ({len(gkeys)} papers): body cells in the right column {g['right']} of "
            f"{g['cells']} ({_ratio(g['right'], g['cells'])}); anywhere in the table "
            f"{g['anywhere']} ({_ratio(g['anywhere'], g['cells'])})"
        )
        kinds = sorted({results[k]["kind"] for k in gkeys if results[k].get("kind")})
        for kind in kinds:
            kk = [k for k in gkeys if results[k].get("kind") == kind]
            gk = totals(results, "grid", kk)
            out.append(f"  {kind}: {gk['right']} of {gk['cells']} ({len(kk)} papers)")
    xkeys = [k for k, r in results.items() if "xml" in r]
    if xkeys:
        x = totals(results, "xml", xkeys)
        out.append(
            f"xml ({len(xkeys)} papers): tables found {x['xml_found']} of {x['xml_tables']}; "
            f"cells recall {_ratio(x['cells_hit'], x['xml_cells'])} ({x['cells_hit']} of "
            f"{x['xml_cells']}), precision {_ratio(x['cells_hit'], x['kept_cells'])}; "
            f"shape {x['shape_ok']} of {x['shape_n']} one-piece tables; stray {x['stray']}"
        )
    return out


def _flat(r: dict[str, Any]) -> dict[str, Any]:
    return {
        f"{part}.{k}": v for part in ("pieces", "grid", "xml") for k, v in r.get(part, {}).items()
    }


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    results = run(args)
    if not results:
        print("nothing scored: no paper of the set is in the corpus folder", file=sys.stderr)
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
            if k not in base:
                continue
            before, now = _flat(base[k]), _flat(r)
            moved = [f"{c} {before.get(c)}->{v}" for c, v in now.items() if before.get(c) != v]
            if moved:
                print(f"  {k}: " + ", ".join(moved))
    return 0
