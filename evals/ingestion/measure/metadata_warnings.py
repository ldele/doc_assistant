"""Metadata and warnings: the extraction record's warnings scored against the public set's truth.

    uv run python -m evals.ingestion.measure metadata-and-warnings HOME [LABEL]

Reads a scratch data home (`index-home`) read-only: its library.db and cached markdown. Each
document's newest record is read through the app's own `ingest.record.as_dict`, so every warning
comes from the predicate the app shows (`ingest.record.WARNINGS`), never a copy. Writes
`<corpus>/outputs/metadata-and-warnings-<label>.json` and prints one table. Moved from the local
EDA script `warnings_measure.py` (2026-12-05); the scoring is unchanged, the truth now read from
`truth/references/counts.yaml`, `truth/metadata/titles-years.yaml`, `truth/metadata/dois.yaml`,
`truth/pdf-tables/` and the publishers' XML.

What a warning is scored against (a *hit* is a warning that names a real fault):

- references_* : truth/references/counts.yaml. A list is *short* when its entries fall below
  the truth by more than the references measure's tolerance (0 for an exact count, 2 for an
  estimate).
- year_before_references : the paper's year is OpenAlex's, or for the arXiv papers the manifest's
  as well. The fault it can see is a stored year *earlier* than both; a later one (on the arXiv
  papers mostly the venue's year) is listed apart and never counted as missed.
- title_is_boilerplate, title_not_on_first_page : the manifest's title (arXiv papers), else
  OpenAlex's, against the stored title, sorted by `title_kind`: right, padded (page text glued
  on), cut (a start of it), wrong. The warnings claim *wrong*; padded and cut are listed as
  faults out of their reach. A blank title is metadata_missing's and left out.
- tables_missed : per page. The unseen sets' COUNTS are complete (every page mentioning a table,
  written blind), so they give precision and recall. A page is a miss when the truth has a table
  piece there and no piece was extracted and none set aside as uncertain. The eval set's truth
  covers only the pages where the finder once left a lonely caption: precision only, and a
  flagged page outside it is *unknown*.
- tables_uncertain : only whether a table is there at all (the truth has no column judgement).
- figures_uncaptioned : the publishers' XML (18 journal papers), per document: a hit when some
  XML figure (eLife supplements and videos left out) matches no app caption by label.
- captions_without_table and caption_only figures are facts the record keeps, not warnings; they
  are scored the same way because the plan named them.

Warnings with nothing to score here are listed with how often they fired: metadata_missing reads
the store's own blanks; references_fewer_than_before, figures_descriptions_dropped and stale need
an earlier run; text_empty_pages has no page-level truth.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

import yaml

from doc_assistant.ingest.record import WARNING_IDS, as_dict, letters, warnings_for

from . import home as homes
from . import jats
from .common import REPO, TRUTH, corpus_root, outputs_dir
from .home import key_of
from .pdf_tables import load_truth as table_truth
from .references import TOLERANCE as TOL
from .references import load_truth as reference_truth

CATEGORY = "metadata-and-warnings"
TITLE_RIGHT = 0.9
META_TRUTH = TRUTH / "metadata" / "titles-years.yaml"
AUTHOR_TRUTH = TRUTH / "metadata" / "authors.yaml"
DOI_TRUTH = TRUTH / "metadata" / "dois.yaml"
EVAL_MANIFEST = REPO / "tests" / "eval" / "corpus_manifest.yaml"

REF_TRUTH = {k: (v["count"], v["kind"]) for k, v in reference_truth().items()}
TABLES_FULL = {k: v["pieces"] for k, v in table_truth("unseen.yaml").items()}  # complete per page
TABLES_PART = {k: v["pieces"] for k, v in table_truth("eval-pages.yaml").items()}  # judged pages


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "n=0"
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} ({max(0, c - h):.0%}-{min(1, c + h):.0%})"


def truth_meta() -> dict[str, dict]:
    out: dict[str, dict] = {}
    truth = yaml.safe_load(META_TRUTH.read_text(encoding="utf-8"))
    for k, m in truth["openalex"].items():
        out[k] = {"title": m.get("title"), "years": {m.get("year")} - {None}}
    man = yaml.safe_load(EVAL_MANIFEST.read_text(encoding="utf-8"))
    for d in man["documents"]:
        k = d["filename"][:-4]
        out.setdefault(k, {"title": None, "years": set()})
        out[k]["title"] = d["title"]
        out[k]["years"].add(d["year"])
    for k, title in truth["printed"].items():
        out[k]["title"] = title
    return out


def _fold(text: str) -> str:
    """Lowercase without accents, so "Bosch" finds "Bösch" and "Grunwald" finds "Grünwald"."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    ).lower()


def author_kind(stored: str | None, truth: dict) -> str:
    """right: the first stored name holds the first author's family name (OpenAlex's, or the one
    the PDF prints); elsewhere: a later stored name does; wrong: none does; blank: none stored."""
    if not (stored or "").strip():
        return "blank"

    def words(name: str) -> set[str]:
        return set(re.findall(r"[^\W\d_]+", _fold(name)))

    # Every word of the family name: a hyphenated one (*Doe-Smith*) is two in both.
    families = [words(truth["family"]), words(truth.get("printed") or truth["family"])]
    holds = [any(f <= words(name) for f in families) for name in stored.split(",")]
    return "right" if holds[0] else "elsewhere" if any(holds) else "wrong"


def title_kind(stored: str | None, true: str) -> tuple[str, float]:
    """``blank`` · ``right`` (letters agree to TITLE_RIGHT) · ``padded`` (the true title whole,
    with page text around it) · ``cut`` (a start of the true title, at least half of it) ·
    ``wrong``. Only ``wrong`` is what the two title warnings claim to catch."""
    s, t = letters(stored or ""), letters(true)
    if not s:
        return "blank", 0.0
    ratio = round(SequenceMatcher(None, s, t, autojunk=False).ratio(), 2)
    if ratio >= TITLE_RIGHT and len(s) <= len(t) * 1.05 and len(t) <= len(s) * 1.05:
        return "right", ratio
    if t in s:
        return "padded", ratio
    if t.startswith(s) and len(s) >= len(t) / 2:
        return "cut", ratio
    return ("right" if ratio >= TITLE_RIGHT else "wrong"), ratio


_MARK = re.compile(r"<!-- table-extracted-by: (?:pdfplumber|rules) page=(\d+) table=\d+ -->")


def read_home(home: Path) -> list[dict]:
    db = homes.open_library(home)
    docs = []
    for d in db.execute("select * from documents"):
        rec = db.execute(
            "select * from extraction_records where document_id=? "
            "order by created_at desc limit 1",
            (d["id"],),
        ).fetchone()
        if rec is None:
            continue
        meta = db.execute("select * from document_meta where document_id=?", (d["id"],)).fetchone()
        year = (meta["year_override"] if meta and meta["year_override"] else None) or d["year"]
        title = None if meta and meta["title_override"] else d["title"]
        row = SimpleNamespace(**{k: rec[k] for k in rec.keys()})  # noqa: SIM118 - Row iterates values
        row.created_at = datetime.fromisoformat(rec["created_at"])
        record = as_dict(
            row,
            d["doc_hash"],
            document_year=year,
            document_title=title,
            document_authors=None if meta and meta["authors_override"] else d["authors"],
            document_doi=d["doi"],
            year_typed=bool(meta and meta["year_override"]),
        )
        md = Path(d["source_cache"]).read_text(encoding="utf-8") if d["source_cache"] else ""
        figs = [
            dict(f)
            for f in db.execute(
                "select page, caption, extraction_method from figures where document_id=?",
                (d["id"],),
            )
        ]
        docs.append(
            {
                "key": key_of(d["filename"]),
                "title": d["title"],
                "authors": d["authors"],
                "doi": d["doi"],
                "year": d["year"],
                "record": record,
                "warnings": {w["id"] for w in record["warnings"]},
                "pieces": Counter(int(p) for p in _MARK.findall(md)),
                "figures": figs,
            }
        )
    return docs


class Score:
    def __init__(self, wid: str, unit: str, scope: str, units: int | None = None):
        self.wid, self.unit, self.scope, self.units = wid, unit, scope, units
        self.tp: list[str] = []
        self.fp: list[str] = []
        self.fn: list[str] = []
        self.unknown: list[str] = []

    def row(self) -> dict:
        fired = len(self.tp) + len(self.fp)
        faults = len(self.tp) + len(self.fn)
        return {
            "warning": self.wid,
            "unit": self.unit,
            "scope": self.scope,
            "fired": fired + len(self.unknown),
            "hits": len(self.tp),
            "false": len(self.fp),
            "missed": len(self.fn),
            "unknown": len(self.unknown),
            "precision": wilson(len(self.tp), fired),
            "recall": wilson(len(self.tp), faults),
            # Raised on a unit with no fault, out of all such units: the rate a user meets.
            "false_alarms": wilson(len(self.fp), self.units - faults) if self.units else "-",
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "unknown_items": self.unknown,
        }


def planted(docs: list[dict], meta: dict, authors_truth: dict, doi_truth: dict) -> dict:
    """The three cross-checks on values put in by hand, because few stored ones are wrong: the true
    value must raise nothing, and a wrong one (the year before, the previous paper's first author,
    a DOI the paper cites) should be named wherever the document states the field at all."""
    out: dict = {}

    def fires(d: dict, wid: str, **values) -> bool:
        record = {**d["record"], "year_typed": False, **values}
        return wid in {w.id for w in warnings_for(record)}

    previous = None
    for d in docs:
        k, stated = d["key"], d["record"]["metadata"].get("stated") or {}
        years = meta.get(k, {}).get("years") or set()
        author = authors_truth.get(k, {})
        family = author.get("printed") or author.get("family")
        own = doi_truth["printed"].get(k) or doi_truth["openalex"].get(k)
        cases = {
            "year_disagrees": (
                bool(set(stated.get("years") or {}) - {"copyright"}),
                [{"document_year": y} for y in years],
                {"document_year": min(years) - 1} if years else None,
            ),
            "authors_disagree": (
                bool(stated.get("first_author")),
                [{"document_authors": family}] if family else [],
                {"document_authors": previous} if previous else None,
            ),
            "doi_disagrees": (
                bool(stated.get("doi")),
                [{"document_doi": own}] if own else [],
                {"document_doi": "10.1000/cited.work"},
            ),
        }
        for wid, (states_it, true, wrong) in cases.items():
            o = out.setdefault(wid, {"documents": 0, "states": 0, "named": 0, "false": []})
            o["documents"] += 1
            o["states"] += states_it
            o["named"] += bool(wrong) and fires(d, wid, **wrong)
            # One true value is enough: both of a paper's years count as right.
            if true and all(fires(d, wid, **v) for v in true):
                o["false"].append(k)
        previous = family or previous
    return out


def score(docs: list[dict], jats_dir: Path) -> tuple[list[dict], dict]:
    meta = truth_meta()
    rows: list[Score] = []
    extra: dict = {}

    # --- references
    ref_w = [
        "references_short_of_cited",
        "references_none",
        "references_heading_only",
        "references_few",
    ]
    with_truth = [d for d in docs if d["key"] in REF_TRUTH]
    scope = f"{len(with_truth)} papers with a counted list"

    def short(d) -> bool:
        tv, kind = REF_TRUTH[d["key"]]
        return int(d["record"]["references"].get("entries") or 0) < tv - TOL[kind]

    for wid in [*ref_w, "any references warning"]:
        s = Score(wid, "document", scope, len(with_truth))
        for d in with_truth:
            fired = (
                bool(d["warnings"] & set(ref_w)) if wid.startswith("any") else wid in d["warnings"]
            )
            e = int(d["record"]["references"].get("entries") or 0)
            label = f"{d['key']} ({e} of {REF_TRUTH[d['key']][0]})"
            if fired:
                (s.tp if short(d) else s.fp).append(label)
            elif short(d):
                s.fn.append(label)
        rows.append(s)
    extra["references_long"] = [
        f"{d['key']} ({d['record']['references'].get('entries')} of {REF_TRUTH[d['key']][0]})"
        for d in with_truth
        if int(d["record"]["references"].get("entries") or 0)
        > REF_TRUTH[d["key"]][0] + TOL[REF_TRUTH[d["key"]][1]]
    ]

    # --- authors and years, as stored (no warning claims them; metadata_missing reads blanks)
    authors_truth = yaml.safe_load(AUTHOR_TRUTH.read_text(encoding="utf-8"))["openalex"]
    by_kind: dict[str, list[str]] = {}
    for d in docs:
        if d["key"] in authors_truth:
            kind = author_kind(d["authors"], authors_truth[d["key"]])
            by_kind.setdefault(kind, []).append(d["key"])
    extra["authors_by_kind"] = {k: len(v) for k, v in sorted(by_kind.items())}
    extra["authors_not_right"] = {
        d["key"]: d["authors"]
        for d in docs
        if d["key"] in authors_truth and d["key"] not in by_kind.get("right", [])
    }
    years_kind: Counter = Counter()
    for d in docs:
        years = meta.get(d["key"], {}).get("years") or set()
        y = d["year"]
        if not years:
            continue
        years_kind[
            "blank"
            if y is None
            else "right"
            if y in years
            else "early"
            if y < min(years)
            else "late"
        ] += 1
    extra["years_by_kind"] = dict(sorted(years_kind.items()))

    # --- DOIs, as stored: right (OpenAlex's, or the version the PDF prints), cut (a start of it),
    # blank (none read: most papers print none where the reader looks), wrong.
    doi_truth = yaml.safe_load(DOI_TRUTH.read_text(encoding="utf-8"))
    dois_kind: dict[str, list[str]] = {}
    for d in docs:
        if d["key"] not in doi_truth["openalex"]:
            continue
        true = {doi_truth["openalex"][d["key"]], doi_truth["printed"].get(d["key"])} - {None}
        got = (d["doi"] or "").lower()
        kind = (
            "blank"
            if not got
            else "right"
            if got in true
            else "cut"
            if any(t.startswith(got) for t in true)
            else "wrong"
        )
        dois_kind.setdefault(kind, []).append(d["key"])
    extra["dois_by_kind"] = {k: len(v) for k, v in sorted(dois_kind.items())}
    extra["dois_not_right"] = {k: v for k, v in sorted(dois_kind.items()) if k in ("cut", "wrong")}

    # --- year
    # The warning can only see a year earlier than the paper's: a later stored year (on the arXiv
    # papers, mostly the venue's) is listed apart, never counted as missed.
    s = Score(
        "year_before_references", "document", f"{len(docs)} papers; fault = too early", len(docs)
    )
    later, refs_years = [], {}
    for d in docs:
        years = meta.get(d["key"], {}).get("years") or set()
        y = d["year"]
        early = y is not None and bool(years) and y < min(years)
        if y is not None and years and y > max(years):
            later.append(f"{d['key']} ({y}; truth {sorted(years)})")
        newest = d["record"]["references"].get("newest_years")
        label = f"{d['key']} ({y}; truth {sorted(years)}; newest refs {newest})"
        if early:
            refs_years[d["key"]] = newest
        if "year_before_references" in d["warnings"]:
            (s.tp if early else s.fp).append(label)
        elif early:
            s.fn.append(label)
    rows.append(s)
    extra["years_later"] = later
    extra["years_too_early_newest_refs"] = refs_years

    # --- what the document states about itself: the year, the first author, the DOI
    kinds = {k: kind for kind, keys in by_kind.items() for k in keys}
    doi_kinds = {k: kind for kind, keys in dois_kind.items() for k in keys}

    def year_off(d) -> bool:
        years = meta.get(d["key"], {}).get("years") or set()
        return d["year"] is not None and bool(years) and d["year"] not in years

    for wid, fault in (
        ("year_disagrees", year_off),
        ("authors_disagree", lambda d: kinds.get(d["key"]) == "wrong"),
        ("doi_disagrees", lambda d: doi_kinds.get(d["key"]) in ("cut", "wrong")),
    ):
        s = Score(wid, "document", f"{len(docs)} papers; the stored value", len(docs))
        for d in docs:
            if wid in d["warnings"]:
                (s.tp if fault(d) else s.fp).append(d["key"])
            elif fault(d):
                s.fn.append(d["key"])
        rows.append(s)
    extra["planted"] = planted(docs, meta, authors_truth, doi_truth)

    # --- titles
    checks = []
    titled = [
        d for d in docs if (d["title"] or "").strip() and meta.get(d["key"], {}).get("title")
    ]
    for wid in ("title_is_boilerplate", "title_not_on_first_page", "any title warning"):
        s = Score(wid, "document", f"{len(titled)} papers with a stored title", len(titled))
        for d in titled:
            true = meta[d["key"]]["title"]
            kind, ratio = title_kind(d["title"], true)
            if wid.startswith("any"):
                checks.append(
                    {
                        "key": d["key"],
                        "ratio": ratio,
                        "kind": kind,
                        "stored": d["title"],
                        "true": true,
                    }
                )
            fired = (
                bool(d["warnings"] & {"title_is_boilerplate", "title_not_on_first_page"})
                if wid.startswith("any")
                else wid in d["warnings"]
            )
            label = f"{d['key']} ({kind} {ratio}: {(d['title'] or '')[:60]!r})"
            if fired:
                (s.tp if kind == "wrong" else s.fp).append(label)
            elif kind == "wrong":
                s.fn.append(label)
        rows.append(s)
    extra["titles_checked"] = sorted(checks, key=lambda c: c["ratio"])
    extra["titles_by_kind"] = Counter(c["kind"] for c in checks)
    extra["titles_blank"] = sorted(d["key"] for d in docs if not (d["title"] or "").strip())

    # --- tables
    s_miss = Score("tables_missed", "page", "unseen 24 papers (complete) + eval lonely pages")
    s_unc = Score("tables_uncertain", "page", "unseen 24 papers: is a table there at all")
    s_cap = Score("captions_without_table (fact)", "caption", "unseen 24 + eval lonely pages")
    partial = []
    for d in docs:
        k, t = d["key"], d["record"]["tables"]
        flagged = (
            set(t.get("pages_without_one") or []) if "tables_missed" in d["warnings"] else set()
        )
        uncertain = set(t.get("uncertain_pages") or [])
        full, part = TABLES_FULL.get(k), TABLES_PART.get(k, {})
        truth = full if full is not None else part
        for p in sorted(flagged):
            label = f"{k} p{p}"
            if full is None and p not in part:
                s_miss.unknown.append(label)
            elif truth.get(p, 0) > 0 and d["pieces"][p] == 0:
                s_miss.tp.append(label)
            else:
                s_miss.fp.append(label)
        if full is not None:
            for p, n in sorted(full.items()):
                got = d["pieces"][p]
                if got == 0 and p not in uncertain and p not in flagged:
                    s_miss.fn.append(f"{k} p{p}")
                elif 0 < got < n:
                    partial.append(f"{k} p{p} ({got} of {n})")
            for p in sorted(uncertain):
                (s_unc.tp if full.get(p, 0) > 0 else s_unc.fp).append(f"{k} p{p}")
        for c in t.get("captions_without_table") or []:
            p = int(c["page"])
            label = f"{k} p{p} {c['caption'][:50]!r}"
            if full is None and p not in part:
                s_cap.unknown.append(label)
            elif truth.get(p, 0) > d["pieces"][p]:
                s_cap.tp.append(label)
            else:
                s_cap.fp.append(label)
    rows += [s_miss, s_unc, s_cap]
    extra["table_pages_partly_extracted"] = partial

    # --- figures (18 journal papers)
    s_fig = Score("figures_uncaptioned", "document", "18 journal papers (XML)")
    s_co = Score("caption_only figures (fact)", "figure row", "18 journal papers (XML)")
    xml = {k: jats.xml_items(p)[0] for k, p in jats.papers(jats_dir).items()}
    s_fig.units = sum(1 for d in docs if d["key"] in xml)
    for d in docs:
        if d["key"] not in xml:
            continue
        xkeys = {f["key"] for f in xml[d["key"]] if f["key"]}
        app_keys = {jats.label_key(f["caption"]) for f in d["figures"] if f["caption"]}
        unmatched = sorted(xkeys - app_keys)
        uncapt = sum(1 for f in d["figures"] if not (f["caption"] or "").strip())
        label = f"{d['key']} ({uncapt} uncaptioned; XML figures unmatched: {unmatched[:4]})"
        if "figures_uncaptioned" in d["warnings"]:
            (s_fig.tp if unmatched else s_fig.fp).append(label)
        elif unmatched:
            s_fig.fn.append(label)
        for f in d["figures"]:
            if f["extraction_method"] == "caption_only":
                lk = jats.label_key(f["caption"] or "")
                lab = f"{d['key']} p{f['page']} {lk}"
                (s_co.tp if lk in xkeys else s_co.fp).append(lab)
    rows += [s_fig, s_co]

    scored = {r.wid for r in rows}
    extra["not_scored"] = {
        w: sum(1 for d in docs if w in d["warnings"])
        for w in sorted(WARNING_IDS | {"stale"})
        if w not in scored
    }
    return [r.row() for r in rows], extra


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure metadata-and-warnings")
    p.add_argument("home", help="a data home built by `index-home`")
    p.add_argument("label", nargs="?", default="current", help="names the output JSON")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding jats/ and outputs/")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    home = Path(args.home)
    corpus = corpus_root(args.corpus)
    docs = read_home(home)
    if not docs:
        print(f"no document with a record in {home}", file=sys.stderr)
        return 1
    rows, extra = score(docs, corpus / "jats")
    out = outputs_dir(corpus) / f"{CATEGORY}-{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"home": str(home), "documents": len(docs), "rows": rows, "extra": extra},
            indent=1,
            default=sorted,
        ),
        encoding="utf-8",
    )
    print(f"{len(docs)} documents with a record in {home}\n")
    print(
        "| warning | unit | fired | hits | false | missed | unknown | precision | recall "
        "| false alarms |"
    )
    print("|---|---|--:|--:|--:|--:|--:|---|---|---|")
    for r in rows:
        print(
            f"| {r['warning']} | {r['unit']} | {r['fired']} | {r['hits']} | {r['false']} | "
            f"{r['missed']} | {r['unknown']} | {r['precision']} | {r['recall']} "
            f"| {r['false_alarms']} |"
        )
    print("\nnot scored (fired on this many documents):", extra["not_scored"])
    for r in rows:
        for kind in ("fp", "fn"):
            if r[kind]:
                print(f"\n{r['warning']} {kind.upper()}: " + "; ".join(r[kind]))
    print("\nplanted (the true value named as a fault; a wrong value named):")
    for wid, o in extra["planted"].items():
        print(
            f"  {wid}: stated by {o['states']} of {o['documents']}; wrong value named "
            f"{o['named']}; true value named {o['false'] or 0}"
        )
    for k in (
        "authors_by_kind",
        "authors_not_right",
        "years_by_kind",
        "dois_by_kind",
        "dois_not_right",
        "references_long",
        "years_later",
        "years_too_early_newest_refs",
        "table_pages_partly_extracted",
        "titles_by_kind",
        "titles_blank",
    ):
        print(f"\n{k}: {extra[k]}")
    print("\ntitles not right:")
    for c in extra["titles_checked"]:
        if c["kind"] != "right":
            print(
                f"  {c['kind']:6} {c['ratio']:.2f} {c['key']}: "
                f"{(c['stored'] or '')[:70]!r} | {c['true'][:60]!r}"
            )
    print(f"\nwrote {out}")
    return 0
