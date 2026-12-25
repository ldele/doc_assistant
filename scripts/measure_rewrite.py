"""Measure the rewrite step: what a question turns into before it is searched. Local model, $0.

A question that follows others is rewritten by the chat model into one that stands alone, and the
rewrite is what is searched. This runs that step and the retrieval over
``tests/eval/rewrite_pairs.yaml``, never the answer. It counts three things: a new question that
had the last one's subject mixed in, a follow-up that was completed, and whether the right document
came first. The counts read words, so ``--out`` keeps every rewrite for a person to read.

Arms (``--arm``, default all):

* ``typed``   the question as typed: no model. What a new subject should score, a follow-up not.
* ``current`` the app's step as it is: `prompts.REWRITE_PROMPT` over the history that fits.
* ``rule``    keeps the question as typed when it stands on its own (`stands_alone`), else
              ``current``.
* ``prompt``  another prompt (`CANDIDATE_PROMPT`).

``rule`` and ``prompt`` also leave the *text* of an answer given from the library's records out of
the history, and keep its question (KI-97). Neither is wired into the app: the prompts change only
through the owner's gate. Refuses a provider that bills, whatever ``.env`` says.

    DOC_DATA_DIR=<the public papers> uv run --no-sync python -m scripts.measure_rewrite \\
        --repeat 3 --out local/rewrite.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml

PAIRS = Path(__file__).resolve().parents[1] / "tests" / "eval" / "rewrite_pairs.yaml"
ARMS = ("typed", "current", "rule", "prompt")
FAMILIES = ("unrelated", "followup", "records")

CANDIDATE_PROMPT = """
Below are an earlier conversation and a new question. Write the question that will be searched for
in a library of documents.

- If the new question names what it is about, it stands on its own: return it exactly as it is. Add
  nothing from the conversation to it, not even its topic.
- If it leans on the conversation (words such as "it", "they", "that", "their model", "what about",
  or no subject at all), replace only those words with the thing they refer to.

Output ONLY the question, nothing else.

Conversation:
{history}

New question: {question}

Question to search for:
"""

#: Words that point back at something said before, and openings that carry a question on. English
#: only: a question in another language is never kept as typed on their account.
_POINTS_BACK = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|him|his|she|her|this|that|these|those|there|such|same|"
    r"other|others|another|former|latter|first one|second one|"
    r"the (?:paper|papers|authors?|model|method|approach|study|work|results?|system))\b",
    re.IGNORECASE,
)
_CARRIES_ON = re.compile(r"^\W*(?:and|but|so|then|also|or|what about|how about)\b", re.IGNORECASE)


def stands_alone(question: str) -> bool:
    """Whether a question can be searched as typed: nothing in it points back, and it names
    something, a word with a capital or a digit after its first letter or after the first word."""
    if _POINTS_BACK.search(question) or _CARRIES_ON.search(question):
        return False
    words = re.findall(r"[^\W_][\w-]*", question)
    # A first word has a capital whatever it is: only what follows its first letter counts.
    seen = [words[0][1:], *words[1:]] if words else []
    named = [w for w in seen if any(c.isupper() or c.isdigit() for c in w)]
    return bool(named)


def holds(text: str, terms: list[str]) -> list[str]:
    """Which ``terms`` start a word of ``text``, case aside ("bias" finds "biases")."""
    return [t for t in terms if re.search(rf"(?<!\w){re.escape(t)}", text, re.IGNORECASE)]


def score(pair: dict[str, Any], rewrite: str) -> dict[str, Any]:
    """What the rewrite brought in: ``carried`` terms of the last subject, ``completed`` or not."""
    typed = pair["q2"]
    new = {k: [t for t in holds(rewrite, pair.get(k, [])) if not holds(typed, [t])] for k in KINDS}
    return {
        "carried": new["carried"],
        "completed": bool(new["completes"]) if pair.get("completes") else None,
        "changed": rewrite.strip() != typed.strip(),
    }


KINDS = ("carried", "completes")


def load_pairs(path: Path = PAIRS) -> list[dict[str, Any]]:
    """Every pair with its family, checked: an id once, a document, and one list of terms."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    pairs = [{**p, "family": family} for family in FAMILIES for p in raw[family]]
    if len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError(f"{path.name}: an id is used twice")
    for p in pairs:
        if not p.get("document") or bool(p.get("carried")) == bool(p.get("completes")):
            raise ValueError(f"{path.name}: {p['id']} needs a document and one list of terms")
    return pairs


def history_of(pair: dict[str, Any], *, keep_records_text: bool) -> list[dict[str, str]]:
    """The messages before the second question, as the app's session holds them."""
    answer = pair.get("a1")
    if answer is None:
        from doc_assistant.answer.record_lookups import answer_record_question

        found = answer_record_question(pair["q1"])
        if found is None:
            raise ValueError(f"{pair['id']}: no record rule answers {pair['q1']!r}")
        answer = found.text if keep_records_text else None
    messages = [{"role": "user", "content": pair["q1"]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


class Rewriter:
    """The four arms over one pipeline."""

    def __init__(self, rag: Any) -> None:
        from langchain_core.prompts import ChatPromptTemplate

        self.rag = rag
        self.candidate = ChatPromptTemplate.from_template(CANDIDATE_PROMPT)

    def _fitted(self, history: list[dict[str, str]], question: str) -> list[dict[str, str]]:
        """The history as the controller fits it to the model's window (A5)."""
        from doc_assistant.answer import context
        from doc_assistant.answer.prompts import REWRITE_PROMPT

        fit = context.fit_history(
            history,
            fixed_tokens=context.estimate_tokens(
                REWRITE_PROMPT.format(history="", question=question)
            ),
            window=context.window_for(self.rag.provider),
            reserve=context.REPLY_RESERVE_TOKENS,
        )
        return fit.messages

    def __call__(self, arm: str, pair: dict[str, Any]) -> str:
        question = str(pair["q2"])
        if arm == "typed" or (arm == "rule" and stands_alone(question)):
            return question
        history = history_of(pair, keep_records_text=arm == "current")
        fitted = self._fitted(history, question)
        if arm != "prompt":
            return str(self.rag.rewrite(question, fitted)).strip()
        from doc_assistant.answer.pipeline import content_text, format_history

        reply = (self.candidate | self.rag.llm).invoke(
            {"history": format_history(fitted), "question": question}
        )
        text = content_text(reply.content) if hasattr(reply, "content") else str(reply)
        return text.strip()


def tally(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, int]]:
    """Per arm and family: runs, and over pairs whether it happened in any run or in every run."""
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        grouped[(r["arm"], r["family"])][r["id"]].append(r)
    out: dict[tuple[str, str], dict[str, int]] = {}
    for key, by_pair in grouped.items():
        runs = [r for rs in by_pair.values() for r in rs]
        leaning = [rs for rs in by_pair.values() if rs[0]["completed"] is not None]
        new = [rs for rs in by_pair.values() if rs[0]["completed"] is None]
        out[key] = {
            "runs": len(runs),
            "new_pairs": len(new),
            "carried_any": sum(any(r["carried"] for r in rs) for rs in new),
            "carried_runs": sum(bool(r["carried"]) for rs in new for r in rs),
            "leaning_pairs": len(leaning),
            "completed_every": sum(all(r["completed"] for r in rs) for rs in leaning),
            "completed_runs": sum(bool(r["completed"]) for rs in leaning for r in rs),
            "pairs": len(by_pair),
            "first_every": sum(all(r["first"] for r in rs) for rs in by_pair.values()),
            "first_runs": sum(bool(r["first"]) for r in runs),
        }
    return out


def report(rows: list[dict[str, Any]]) -> str:
    """The counts as a table; a pair is the unit, its runs are repeats of the same pair."""
    lines = [
        "| Family | Arm | Subject carried: pairs, runs | Completed: pairs every run, runs | "
        "Right document first: pairs every run, runs |",
        "|---|---|---|---|---|",
    ]
    counts = tally(rows)
    for family in FAMILIES:
        for arm in ARMS:
            c = counts.get((arm, family))
            if c is None:
                continue
            per = c["runs"] // c["pairs"]
            carried = (
                f"{c['carried_any']} of {c['new_pairs']}, "
                f"{c['carried_runs']} of {c['new_pairs'] * per}"
                if c["new_pairs"]
                else "-"
            )
            completed = (
                f"{c['completed_every']} of {c['leaning_pairs']}, "
                f"{c['completed_runs']} of {c['leaning_pairs'] * per}"
                if c["leaning_pairs"]
                else "-"
            )
            first = f"{c['first_every']} of {c['pairs']}, {c['first_runs']} of {c['runs']}"
            lines.append(f"| {family} | {arm} | {carried} | {completed} | {first} |")
    return "\n".join(lines)


def run(arms: list[str], repeat: int, only: str | None = None) -> list[dict[str, Any]]:
    """Every arm on every pair, ``repeat`` times (``typed`` once: it cannot vary)."""
    from doc_assistant.answer.pipeline import RAGPipeline
    from doc_assistant.providers import providers

    rag = RAGPipeline()
    if providers.describe(rag.provider, rag.model).billing.kind != "nobody":
        raise SystemExit(f"refusing to run on {rag.provider}: it bills. Set LLM_PROVIDER=ollama.")
    rewriter = Rewriter(rag)
    ranked: dict[str, tuple[list[str], float | None]] = {}

    def search(question: str) -> tuple[list[str], float | None]:
        if question not in ranked:
            hits = rag.retrieve_with_scores(question, use_multi_query=False)
            files = [str(doc.metadata.get("filename", "")) for doc, _ in hits]
            ranked[question] = (files, float(hits[0][1]) if hits else None)
        return ranked[question]

    rows = []
    for pair in load_pairs():
        if only and only not in pair["id"]:
            continue
        for arm in arms:
            for trial in range(1 if arm == "typed" else repeat):
                started = time.monotonic()
                rewrite = rewriter(arm, pair)
                seconds = time.monotonic() - started
                files, best = search(rewrite)
                rows.append(
                    {
                        "id": pair["id"],
                        "family": pair["family"],
                        "arm": arm,
                        "trial": trial,
                        "typed": pair["q2"],
                        "rewrite": rewrite,
                        **score(pair, rewrite),
                        "first": bool(files) and files[0].startswith(pair["document"]),
                        "found": any(f.startswith(pair["document"]) for f in files),
                        "best_score": best,
                        "files": files,
                        "rewrite_seconds": round(seconds, 2),
                    }
                )
        print(f"{pair['id']}: done", file=sys.stderr, flush=True)
    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--arm", action="append", choices=ARMS, help="repeatable; default: all")
    parser.add_argument("--repeat", type=int, default=3, help="runs of each pair (default 3)")
    parser.add_argument("--only", help="pairs whose id holds this text")
    parser.add_argument("--out", type=Path, help="write every rewrite here as JSON")
    parser.add_argument("--dry-run", action="store_true", help="list the pairs, run nothing")
    args = parser.parse_args()
    if args.dry_run:
        for p in load_pairs():
            print(f"{p['id']}: {p['q2']}  [{'as typed' if stands_alone(p['q2']) else 'rewrite'}]")
        return
    rows = run(args.arm or list(ARMS), max(1, args.repeat), args.only)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(report(rows))


if __name__ == "__main__":
    main()
