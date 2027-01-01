"""List the concepts the library's papers name (ADR-080) — the app's *Suggested concepts*, from a
terminal. Zero LLM, nothing sent anywhere.

Dry run by default: prints the suggestions and writes nothing. ``--apply`` replaces the stored
list the app shows. Neither touches the vocabulary or an answer: taking a suggestion on is the
user's, in *Manage keywords*.

Usage:
    python -m scripts.build_concept_suggestions              # dry run
    python -m scripts.build_concept_suggestions --limit 100  # print more of them
    python -m scripts.build_concept_suggestions --apply      # replace the stored list
"""

from __future__ import annotations

import argparse
import sys

from doc_assistant.knowledge.concept_suggestions import (
    SuggestionsResult,
    build_concept_suggestions,
)

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def format_report(result: SuggestionsResult, limit: int) -> str:
    several = [s for s in result.suggestions if len(s.document_ids) > 1]
    out = [
        f"Documents read:             {result.n_documents}",
        f"Suggestions:                {len(result.suggestions)}",
        f"  used in several papers:   {len(several)}",
        f"  from one paper:           {len(result.suggestions) - len(several)}",
        "",
    ]
    for s in result.suggestions[:limit]:
        short = f"  ({', '.join(s.short_forms)})" if s.short_forms else ""
        out.append(f"{len(s.document_ids):>5} docs {s.titles:>5} titles  {s.label}{short}")
    if len(result.suggestions) > limit:
        out.append(f"... and {len(result.suggestions) - limit} more (--limit)")
    out.append("")
    out.append("Written." if result.applied else "Dry run: nothing written. --apply to write.")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--apply", action="store_true", help="replace the stored list")
    parser.add_argument("--limit", type=int, default=40, help="how many to print (default 40)")
    args = parser.parse_args()
    if args.apply:
        from doc_assistant.db.migrations import init_db

        init_db()
    print(format_report(build_concept_suggestions(apply=args.apply), max(0, args.limit)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
