<!-- status: active · updated: YYYY-MM-DD · class: living · tags: <subject> -->

# FEATURE-NNN — <feature name>

> **What the app contains, and how much of it is real.** One file per user-visible capability.
> **Target: ≤400 tokens for the required half.** This is an index, not an essay — *why* belongs in
> the ADRs it links, *what to build* in the SPEC, *when* in the ROADMAP, *how the code is arranged*
> in `docs/architecture.md`. If this file starts arguing, the argument belongs in an ADR.

- **State:** planned | building | shipped | retired
- **Since:** YYYY-MM-DD

## What it does

<Two sentences, in the words a user would use. Not the implementation.>

## Surface

<One row per behaviour someone can observe. **`Verified by` names what would FAIL if the row were
false** — the same question rule 16 asks of an ADR. `—` is a valid answer and the honest one when
nothing checks it; a table of `—` is exactly the finding this file exists to surface. Mark a row
**uncertain** when it ships but you do not trust it, and put the number next to it.>

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| <what a user can do> | shipped | `tests/test_x.py::test_y` |
| <what a user can do> | building | — |
| <what a user can do> | **uncertain** | measured YYYY-MM-DD: <the number that worries you> |

## Links

<One per line, each naming the relationship. Write each document as a markdown link, never a path
in backticks: rule 4b fails on a link whose target is gone, and the reverse index
(`cpc-docs-index --of <doc>`) reads links to answer "what depends on this feature" (cpc ADR-138).>

- **Decided by:** [ADR-NNN](../decisions/ADR-NNN-<slug>.md) — <what it settled>
- **Built to:** [SPEC-<slug>](../specs/SPEC-<slug>.md)
- **Drawn in:** [SCREEN-NNN](../wireframes/SCREEN-NNN-<slug>.md) — <its wireframe or mock; a
  prototype by its row in `docs/wireframes/PROTOTYPES.md`. Delete the line when nothing was drawn>
- **Studied in:** [RESEARCH-<slug>](../research/RESEARCH-<slug>.md) — <the data study or proof of
  concept, and what it showed. Delete the line when there is none>
- **Roadmap:** <row or phase>
- **Known issues:** KI-N — <one clause>

---

<!-- EVERYTHING BELOW IS OPTIONAL. Fill it only for a feature with no prior art to stand on —
     where you are testing a belief rather than assembling a known thing. For ordinary features,
     delete this half: an empty section costs a reader more than a missing one. -->

## Hypothesis (frontier features only)

<What you believe will work, and the outcome you expect. State it so reality can contradict it.>

## Grounding

<Prior-art tier: who did this before, with a link — the source you are standing on.
Frontier tier: no prior art, so name the hypothesis→test that stands in for one, and link the
rigor check that runs it.>

## Design choices & why

| Component | What it does | Choice | Why this over the alternatives |
|-----------|--------------|--------|--------------------------------|
| <stage>   | <role>       | <approach> | <the reason, not "best practice"> |

## Real-life outcome

<Filled at validation: what actually happened versus the hypothesis. Link the eval that proved it
and any known issue it surfaced. Empty until validated — and an empty one that is months old is
itself a finding.>
