"""Measure citations written in words ("According to Source 6"), which the app counts as uncited
(ROADMAP 90). Local models only, $0. Nothing here is wired into the app.

``collect`` asks installed local models the questions of ``tests/eval/written_citations/`` over the
passages the app retrieves for them, with the app's own answer prompt. It asks at most 60 times and
refuses a provider that bills.

    DOC_DATA_DIR=<the public papers> python -m scripts.measure_written_citations collect \\
        --model llama3.1:8b --model qwen2.5:7b --out local/answers.json

``score`` reads recorded answers and counts every form in which an uncited sentence names a source.
It then applies two rules on top of today's reader: ``tag``, ``words``, and ``both`` together. It
counts each sentence that would turn from uncited to cited, what the release check would say of
each answer, and what the coverage score would move by. The answers it reads are the ones in the
repository; ``--store`` adds an evaluation store of the public cases, ``--out`` writes every
sentence that moves, for a person to read. What was read by hand is in ``readings_*.json``.

    python -m scripts.measure_written_citations score --out local/moved.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml

EVAL = Path(__file__).resolve().parents[1] / "tests" / "eval"
FOLDER = EVAL / "written_citations"
JUDGED = EVAL / "judge_check" / "h5_2026-11-16"
#: The most local answers one collection may ask for: the computer is shared.
MOST_ANSWERS = 60
#: The passages an answer is written from. A store does not keep the count, so the locked number
#: stands in for it.
PASSAGES = 10

# The answer prompt puts each passage between ``<source n="3" file="paper.pdf">`` and
# ``</source>``. A model that copies the tag names the passage, in any bracket or none:
# ``[source n="3"]``, ``<source n="3" file="paper.pdf">``, ``source n="3"``.
_TAG = re.compile(r'\bsource\s+n\s*=\s*"(\d{1,2})"', re.IGNORECASE)
# "Source 6", "Sources 2, 4 and 5", with a capital, so that "open source 3" is left alone. Not a
# section ("Source 4.1") and not a range ("Sources 1-10"), which names no passage in particular.
_NUMBER = r"\d{1,2}(?!\d|\.\d|\s*[-\u2010-\u2015]\s*\d)"
_WORDS = re.compile(
    rf"\bSources?\s+({_NUMBER}(?:\s*(?:,\s*and|,|;|&|and)\s*(?:Sources?\s+)?{_NUMBER})*)"
)
_DIGITS = re.compile(r"\d+")

RULES: dict[str, tuple[re.Pattern[str], ...]] = {
    "tag": (_TAG,),
    "words": (_WORDS,),
    "both": (_TAG, _WORDS),
}

#: Every form an uncited sentence is searched for. Wider than any rule, so that what a rule leaves
#: out is known too.
FORMS: dict[str, re.Pattern[str]] = {
    "*Source 6*, any case": re.compile(r"\bsources?\s+(?:no\.?\s*|number\s*|#\s*)?\d+", re.I),
    'the prompt\'s tag copied, *source n="6"*': re.compile(r"\bsource\s+n\s*=", re.I),
    "another word and a number (*passage 6*, *Quelle 6*)": re.compile(
        r"\b(?:passage|document|paper|excerpt|reference|ref|quelle|dokument|note|article|study)s?"
        r"\.?\s+\d+\b",
        re.I,
    ),
    "a number in round brackets, *(6)*": re.compile(r"\(\d{1,2}(?:\s*,\s*\d{1,2})*\)"),
    "a file name": re.compile(r"\b[\w-]+\.(?:pdf|md)\b", re.I),
    "authors and a year": re.compile(r"\bet al\.?,?\s*\(?(?:19|20)\d\d"),
    "a raised number or another bracket": re.compile(
        r"[\u00b9\u00b2\u00b3\u2070-\u2079\u3010]|\[\^\d"
    ),
}


def collect(models: list[str], out: Path, only: list[str] | None = None) -> None:
    """One answer per question and model, written after each so a stopped run keeps its work."""
    from doc_assistant.answer.pipeline import RAGPipeline
    from doc_assistant.providers import providers

    questions = yaml.safe_load((FOLDER / "questions.yaml").read_text(encoding="utf-8"))
    questions = [q for q in questions if not only or q["id"] in only]
    if len(questions) * len(models) > MOST_ANSWERS:
        asked = len(questions) * len(models)
        raise SystemExit(f"{asked} answers asked for, {MOST_ANSWERS} at most")
    rows = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else []
    done = {(r["id"], r["model"]) for r in rows}
    rag = RAGPipeline()
    if providers.describe(rag.provider, rag.model).billing.kind != "nobody":
        raise SystemExit(f"refusing to run on {rag.provider}: it bills. Set LLM_PROVIDER=ollama.")
    passages = {
        q["id"]: [d for d, _ in rag.retrieve_with_scores(q["question"])] for q in questions
    }
    for model in models:
        rag.set_chat_model("ollama", model)
        for q in questions:
            if (q["id"], model) in done:
                continue
            started = time.monotonic()
            answer = "".join(rag.stream_answer(q["question"], passages[q["id"]])).strip()
            rows.append(
                {
                    "id": q["id"],
                    "kind": q["kind"],
                    "model": model,
                    "question": q["question"],
                    "files": [str(d.metadata.get("filename", "")) for d in passages[q["id"]]],
                    "seconds": round(time.monotonic() - started, 1),
                    "answer": answer,
                }
            )
            out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{model} {q['id']}: {len(answer)} characters", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Answer:
    """One recorded answer: which set it comes from, its name there, its question's kind."""

    origin: str
    name: str
    kind: str
    text: str


@dataclass(frozen=True)
class Moved:
    """A sentence that is uncited today and that a rule reads as citing ``numbers``."""

    origin: str
    name: str
    text: str
    numbers: list[int]
    form: str


def numbers_in_words(text: str, rule: str) -> list[int]:
    """The source numbers ``rule`` reads in ``text`` that today's reader does not, in order."""
    found = [
        (m.start(), int(digits))
        for pattern in RULES[rule]
        for m in pattern.finditer(text)
        for digits in _DIGITS.findall(m.group(1))
    ]
    return [n for _, n in sorted(found)]


def recorded_answers(store: Path | None = None) -> list[Answer]:
    """The public answers in the repository, and a store's. Answers from the library's records are
    left out: a rule writes them, they name no passage, and nothing checks them for citations."""
    out: list[Answer] = []
    for path in sorted(FOLDER.glob("answers_*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        out += [
            Answer("new, local", f"{r['model']}/{r['id']}", r["kind"], r["answer"])
            for r in rows
            if r["answer"]
        ]
    sample = json.loads((JUDGED / "sample.json").read_text(encoding="utf-8"))
    family = {s["item"]: s["family"] for s in sample}
    out += [Answer("judge check, local", s["item"], s["family"], s["answer"]) for s in sample]
    claude = json.loads((JUDGED / "haiku_answers.json").read_text(encoding="utf-8"))["items"]
    out += [Answer("judge check, Claude", k, family[k], v["answer"]) for k, v in claude.items()]
    if store is not None:
        import duckdb

        with duckdb.connect(str(store), read_only=True) as conn:
            stored = conn.execute(
                "select substr(r.id, 1, 8), r.config_json, c.case_id, c.family, c.answer"
                " from case_results c join runs r on r.id = c.run_id"
                " where c.answer is not null order by r.started_at, c.case_id"
            ).fetchall()
        out += [
            Answer(f"release, {json.loads(config)['column']}", f"{run}/{case}", kind, text)
            for run, config, case, kind, text in stored
        ]
    return [a for a in out if a.kind != "records"]


def moved_sentences(answers: list[Answer], rule: str) -> list[Moved]:
    """Every sentence that ``rule`` would turn from uncited to cited."""
    from doc_assistant.integrity.synthesis import cited_source_numbers, split_sentences

    out: list[Moved] = []
    for a in answers:
        for s in split_sentences(a.text):
            numbers = numbers_in_words(s, rule)
            if numbers and not cited_source_numbers(s):
                form = "tag" if _TAG.search(s) else "words"
                out.append(Moved(a.origin, a.name, s, numbers, form))
    return out


def verdict(text: str, rule: str | None = None) -> str:
    """The release check's reading of an answer (`release_preflight.classify_turn`), today or with
    ``rule`` on top: cited, unresolved (it tried, in a form nothing reads) or uncited."""
    from doc_assistant.integrity.synthesis import audit_citations

    audit = audit_citations(text, PASSAGES)
    written = numbers_in_words(text, rule) if rule else []
    if audit.valid or any(1 <= n <= PASSAGES for n in written):
        return "cited"
    return "unresolved" if audit.malformed or audit.out_of_range else "uncited"


def coverage(text: str, rule: str | None = None) -> float | None:
    """Share of an answer's sentences that carry a citation, as `CitationCoverageScorer` has it."""
    from doc_assistant.integrity.synthesis import cited_source_numbers, split_sentences

    sentences = split_sentences(text)
    if not sentences:
        return None
    held = sum(
        bool(cited_source_numbers(s) or (rule and numbers_in_words(s, rule))) for s in sentences
    )
    return held / len(sentences)


def _mean(values: list[float | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(known) / len(known):.4f}" if known else "-"


def report(answers: list[Answer]) -> str:
    """The counts, as the baseline's tables."""
    from doc_assistant.integrity.synthesis import cited_source_numbers, split_sentences

    origins = list(dict.fromkeys(a.origin for a in answers))
    total: Counter[str] = Counter()
    uncited: dict[str, list[str]] = defaultdict(list)
    for a in answers:
        for s in split_sentences(a.text):
            total[a.origin] += 1
            if not cited_source_numbers(s):
                uncited[a.origin].append(s)

    def row(name: str, counts: list[int]) -> str:
        return f"| {name} | " + " | ".join(str(c) for c in counts) + " |"

    head = ["| | " + " | ".join(origins) + " |", "|---|" + "---:|" * len(origins)]
    lines = [*head, row("Answers", [sum(a.origin == o for a in answers) for o in origins])]
    lines.append(row("Sentences", [total[o] for o in origins]))
    lines.append(row("Uncited today", [len(uncited[o]) for o in origins]))
    for name, pattern in FORMS.items():
        found = [sum(bool(pattern.search(s)) for s in uncited[o]) for o in origins]
        lines.append(row(name, found))
    lines += ["", *head]
    for rule in RULES:
        by_origin = Counter(m.origin for m in moved_sentences(answers, rule))
        lines.append(row(f"Cited with `{rule}`", [by_origin[o] for o in origins]))
    lines += ["", "| Answers | Verdict today | With `tag` | With `both` | How many |"]
    lines.append("|---|---|---|---|---:|")
    turns = Counter(
        (a.origin, verdict(a.text), verdict(a.text, "tag"), verdict(a.text, "both"))
        for a in answers
    )
    lines += [f"| {' | '.join(seen)} | {n} |" for seen, n in sorted(turns.items())]
    lines += ["", "| Citation coverage, mean | Today | With `tag` | With `both` |"]
    lines.append("|---|---:|---:|---:|")
    for o in origins:
        for kind in dict.fromkeys(a.kind for a in answers if a.origin == o):
            texts = [a.text for a in answers if a.origin == o and a.kind == kind]
            means = [_mean([coverage(t, rule) for t in texts]) for rule in (None, "tag", "both")]
            lines.append(f"| {o}, {kind} | {' | '.join(means)} |")
    return "\n".join(lines)


def readings_table() -> str:
    """What a person found in each sentence that moves, by the form that moved it."""
    rows: list[dict[str, str]] = []
    for path in sorted(FOLDER.glob("readings_*.json")):
        rows += json.loads(path.read_text(encoding="utf-8"))
    tally = Counter((r["form"], r["reading"]) for r in rows)
    lines = ["| Read by hand | `tag` | `words` |", "|---|---:|---:|"]
    for reading in dict.fromkeys(r["reading"] for r in rows):
        lines.append(f"| {reading} | {tally[('tag', reading)]} | {tally[('words', reading)]} |")
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    asks = sub.add_parser("collect", help="ask installed local models, at most 60 answers")
    asks.add_argument("--model", action="append", required=True, help="repeatable")
    asks.add_argument("--question", action="append", help="repeatable; default: all twelve")
    asks.add_argument("--out", type=Path, required=True)
    scores = sub.add_parser("score", help="count the forms and what each rule would change")
    scores.add_argument("--store", type=Path, help="an evaluation store of the public cases")
    scores.add_argument("--out", type=Path, help="write every sentence that moves here as JSON")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.model, args.out, args.question)
        return
    answers = recorded_answers(args.store)
    if args.out:
        rows = [asdict(m) for m in moved_sentences(answers, "both")]
        args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(report(answers), readings_table(), sep="\n\n")


if __name__ == "__main__":
    main()
