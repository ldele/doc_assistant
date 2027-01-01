<!-- status: active · updated: 2027-01-01 (mentions and suggested concepts; the graph counts every form); 2026-12-24 (a model pass says its number of calls first); 2026-12-24 (reference lists counted apart; the gap list says when it is behind); 2026-12-08 (mermaid charts: short lines and column layouts, so GitHub's renderer neither re-wraps nor shrinks them); 2026-12-07 (the mermaid charts redrawn against the code and restyled: derived and curated groups, wiki fed by document similarity); 2026-11-02 (the plan's archived path; 2026-10-18: C2: KL1b closed, the gap list is the per-concept classification; wiki row: KI-65 fixed, a large topic is summarised from a sample its note names; trust table: taxonomy placement states its three measured runs (RG-015) and the wiki row is added (RG-018); the wiki reads similarity edges, communities opt-in; the term signals the concept panel shows; 2026-10-14, presence: a form's words joined any way are one form, KI-63; 2026-10-09: what the user's marks on the 22 forms did to presence — ADR-054 addendum; presence reads the document's prose, not figure chunks — ROADMAP 97; 2026-10-01: concepts and terms; presence counts exact forms, broad forms beside — ADR-054) · class: living -->

# The knowledge layer — what the concept graph is for, and which of its signals you can trust

The one-page orientation for the concept graph, the gap layer, epistemics markers and the wiki:
**why they exist, how they connect, and what each output is actually worth.** Sibling of
[`how-answers-work.md`](how-answers-work.md), which does the same for the answer path.

This file is a **map, not a source of truth**. Mechanism detail lives in
[`architecture.md`](architecture.md) § *Concept & knowledge system*; the design record lives in
`docs/specs/feature-concept-graph.md` and the ADRs cited per section. Where they disagree with this
page, they win — but tell this page.

> **Why this page exists.** The purpose was written down (in a feature spec), the mechanism was
> written down (in architecture.md), and the decisions were written down (across nine ADRs) — but
> nothing connected them, so nothing noticed when an output stopped matching the purpose. That is
> not hypothetical: see *Trust status* below.

---

## 1. The job

From `feature-concept-graph.md` § *The job* (locked with the user 2026-07-17) — **three questions,
one surface**:

1. **Corroboration** — *"is this concept backed by more than one source?"* In the user's words:
   *"Technically, having a single source is not good."* A method known only from the paper that
   invented it has had no independent evaluation, replication or critique.
2. **Coverage** — *"have I read the field?"* A PhD student must cover a literature; a professor
   covers a field plus contingent ones.
3. **Navigation** — *"explore the sources through the graph"*, down to the chunks.

**This is not an Obsidian-style corpus browser.** ADR-004's north star: *surface what the user (and
the LLM) cannot see — concepts the corpus under-supports, claims it cannot source, and directions
the user did not think to look.* **The graph is the substrate; the gaps are the payload.**

### The intent behind those three questions (user, 2026-08-03)

The three questions above are the surface description. The product intent, stated directly, is what
they are *for*:

> *"The goal is to see which claims are unsubstantiated and where are the knowledge gaps inside the
> documentation. … The most barebone goal of the graph feature is to be able to classify knowledge
> per concept in order to find the gaps where the user, for a given subject, should find more
> resources and documents. It is supposed to both expose the gaps and make research of information
> easier. … We want epistemics feature. That is the idea."*

Three consequences worth holding on to:

1. **The output is an acquisition instruction.** Not "here is your corpus" but *"for this subject,
   go find more on X."* A gap that does not point somewhere has not done its job.
2. **The unit is the concept.** Knowledge classified *per concept*. Note that today's epistemics
   classifies **edges** (concept pairs) and reaches concepts only by aggregating them — a unit
   mismatch with the goal, recorded in ADR-041.
3. **A gap is a deviation from expected structure, not an absolute count.** The user's framing:
   *concepts are linked in general to predictable things.* That is what makes "missing" detectable —
   and it means the expected structure needs a source (the curated taxonomy, ADR-028; or the
   external Tier-2b reach ADR-004 deferred). It is the same reference-class argument ADR-040 reached
   from the other direction.

**And a distinction that is easy to lose:** all three of B1's questions are answerable by **counting
documents** — corroboration is `len(doc_ids) >= 2`, coverage is presence per field, navigation is
`node → doc_ids → chunk_keys` — so the *skeleton* needs no LLM, and RG-014 graded `single_source`, a
document count, as the one detector that is a *"TRUE POSITIVE — the product thesis"*. **That is an
argument about how to build the substrate cheaply, not an argument that epistemics is optional.**
Epistemics is wanted; it is the part that has to be built on evidence rather than on labels.

---

## 2. The vocabulary — one table, concepts and terms

There is **one** `Concept` table (ADR-015): keyword families and graph nodes are the same rows, so
there is never a second vocabulary to reconcile. Its text-bearing rows are of two kinds (ADR-054):
a **concept** is a row you have taken on, and a **term** is a string the library uses that nobody
has. On the reference library that is 13 concepts and 344 terms (2026-10-01).

| | what it means | who sets it |
|---|---|---|
| `kind = concept` / `domain` | a text-bearing row, or an ANZSRC field node (ADR-028) | seeding / curation |
| `graph_include` | **opt-in** — the row is a *concept*: it is on the graph (ADR-018), and definitions, merge and `is_a` proposals, field placement and gaps read it. Without the flag the row is a *term* | Manage keywords, or the CLI; the graph UI is read-only (ADR-017) |
| a form's `breadth` | *exact* — the form always means the concept, and its documents are the concept's presence; or *broad* — it also means other things, and its documents are listed beside presence, never in it. Unset reads as exact | Manage keywords, per form |

A concept has a **name** (its label, free text, shown as the library writes it) and **forms** (the
strings matched for it). A term keeps its row, stays searchable and still works as a keyword
family; nothing is stored about its meaning, and opening one shows how the library uses it.

`graph_include` is load-bearing history: one `seed_concepts --promote-all` in 2026-07 flooded the
graph to 357 rows. The flag is what keeps the graph a chosen vocabulary while
`library.list_keyword_families()` deliberately still shows everything. The 344 rows that run made
are the terms: kept, and no longer read by the features that need a meaning.

---

## 3. Two graph layers over the same nodes — never conflate them

| layer | what | store | lifecycle |
|---|---|---|---|
| **Derived** (association) | co-occurrence edges + Louvain communities (**Node A**), plus optional LLM relation/stance (**Node B**) | `concept_edges` + `data/skeleton/skeleton.json` | **dropped and rebuilt** every `build_concept_skeleton` (~7 s, deterministic) |
| **Curated** (classification) | the user's `is_a` / `in_field` SKOS DAG (ADR-028) | `concept_hierarchy` | **survives rebuilds** |

**The load-bearing rule: curated structure must never live in `concept_edges`**, because a routine
rebuild would wipe it — the KI-17 / KI-20 class of bug.

**Node A is zero-LLM** — co-occurrence ≥ 2 (ADR-008) plus presence in every form (ADR-059), deterministic and
idempotent. **Node B is a confined LLM pass that only annotates existing edges**; it never creates a
node or an edge. `build_concept_skeleton --apply` *without* `--enrich` **silently wipes** Node-B
annotations — rebuild with `--apply --enrich` together.

---

## 4. The pipeline, end to end

```mermaid
flowchart TB
    ING[("Passages")] --> KW["keywords.py<br/>termhood<br/>ADR-006"]
    KW --> CON[("Vocabulary<br/>concepts<br/>and terms<br/>ADR-054")]

    subgraph DER["Derived · rebuilt"]
        NA["Node A<br/>concept_skeleton.py<br/>co-occurrence<br/>no LLM<br/>ADR-008"]
        NB["Node B<br/>LLM relation<br/>and stance"]
        SK[("skeleton.json<br/>concept_edges")]
        NA --> SK
        NA -. optional .-> NB
        NB -.-> SK
    end

    subgraph CUR["Curated · kept"]
        TAX["taxonomy.py<br/>is_a, in_field<br/>ADR-028"]
    end

    CON --> DER
    CON --> CUR

    SK --> GAPS["gaps.py<br/>isolated,<br/>thin bridges"]
    SK --> EPI["epistemics.py<br/>weights on<br/>passages"]
    SK --> GV["Graph view<br/>read-only<br/>ADR-017"]
    DS[("doc_vectors.py<br/>similarity")] --> WIKI["wiki.py<br/>notes by<br/>similarity"]
    SK -. opt-in .-> WIKI

    GAPS --> GL["Gap list"]
    EPI --> STRIP["Source strip,<br/>claim markers<br/>ADR-027"]

    classDef step fill:#dbe8f7,stroke:#4a74a8,color:#10243d
    classDef store fill:#f3e6c9,stroke:#a07a2c,color:#3a2a08
    classDef model fill:#e7def5,stroke:#7656a3,color:#2a1a45
    classDef check fill:#d9eedd,stroke:#3f8550,color:#0e2c16
    class KW,NA,TAX,GAPS,EPI,WIKI step
    class ING,CON,SK,DS store
    class NB model
    class GV,GL,STRIP check
    style DER fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style CUR fill:none,stroke:#8b949e,stroke-dasharray:4 3
```

**Everything here is a sidecar.** The Enrichment-Layer Pattern applies throughout: derived data is
regenerable, idempotent, and never mutates the chunk store. The answer path *reads* this layer; it
never depends on it. Deleting `skeleton.json` costs you the graph, not your answers.

---

## 5. What each consumer takes

| consumer | what it reads | LLM? |
|---|---|---|
| **Gap list** (`gaps.py`, ADR-004) | node degree, `doc_ids`, unsupported claims | no (Tier-1); a quarantined suggestion pass exists (Tier-2a) |
| **Epistemics markers** (`epistemics.py`, ADR-027) | node `coverage` / `direction` → `chunk_epistemics` → the strip and the answer layer | **only via Node-B stance** |
| **Wiki / synthesis** (`wiki.py`) | document-similarity edges by default; Louvain communities only with `--use-concept-communities` (RG-018 kept it off) | for the note text |
| **Graph UI** (ADR-017) | the whole skeleton, read-only | no |

---

## 6. Trust status — read this before believing a number

Signals in this layer are **not** equally sound. Re-read against the code and the live library on
**2026-09-16** (KL1; the 2026-08-03 table it replaces is in git history):

| signal | status | why |
|---|---|---|
| **`single_source`** | ✅ **trustworthy — the product thesis** | a document count; RG-014 graded it a true positive |
| Concept presence / navigation | ✅ trustworthy | 534 chunk keys across 30 documents for the 13 graph concepts (2026-09-16); a taxonomy field node is refused at every write and filtered on the graph's own read (ROADMAP 54, 2026-09-17). **Case-aware where the library writes a name with a capital** (ADR-053 decision 3, 2026-09-30): `Cre` no longer counts `CRE`, nor `dIN` "vitamin Din". Measured on 357 rows (13 concepts, 344 terms): 16 lose documents, 9 of them for the better — another word, a surname, OCR noise — and 7 losing the same name lower-cased in bibliography titles; one graph concept moves (`cre`, 7 → 6). Takes effect at the next rebuild (`tests/eval/baselines/written_forms_2026-09-30.md`). **Counts a concept's exact forms** (ADR-054, 2026-10-01): a form you mark *broad* is matched separately and its documents are listed beside the concept, never counted in it, so edges and gaps do not see them. An unmarked form is exact — with nothing marked, a rebuild gives the same presence, edges and graph version as before the change (`tests/eval/baselines/names_and_forms_2026-10-01.md`). With the 22 forms marked (the user, 2026-10-09: 10 broad) four concepts count 14 fewer documents between them, each listed beside its concept through one named form, and 30 links become 25; whether a mark is right is one reader's judgement per form (`tests/eval/baselines/forms_marked_2026-10-09.md`). The graph names the concepts whose name or forms changed since it was built. **Reads the document's prose** (ROADMAP 97, 2026-10-09): a described figure is stored as a chunk of its own — its caption, the vision model's description and a copy of the passage that cites it — and that chunk is not read here, so a model's wording cannot make a concept present and a cited passage is not counted twice. On the 13 concepts no document, link or gap row moved when this changed, and three links rest on one or two fewer shared chunks; over the 357 rows 24 of 1,103 concept–document pairs went, all terms, each a word found only in a description (`tests/eval/baselines/prose_parents_2026-10-09.md`). **A form's words joined any way are one form** (KI-63, 2026-10-14): a space, a hyphen or a dash between two words matches any of them, across a wrapped line but not a paragraph break, so `ssp bfd` finds "SSp-bfd" and `cosine-similarity` "cosine similarity". On the 13 concepts no document, link or gap row moved and four count a few more mentions; over the 357 rows 38 concept–document pairs were gained and none lost (`tests/eval/baselines/hyphen_matcher_2026-10-14.md`). **Reads the document's own text, not its reference list** (ROADMAP 95, 2026-12-24): a concept named only in a cited title is not present; the panel shows the lists that name it apart, with a count of their own. On 28 public papers and 18 concepts, 22 of 128 concept–document pairs and 5 of 47 links went, and two gaps appeared (one single source, one isolated); 60 removed mentions read by eye were all in a list. A list the cut does not find (3 of 52 papers) still counts, and a passage holding both is divided where the list starts (`tests/eval/baselines/reference_mentions_2026-12-24.md`). **Counts every form** (ADR-059, 2027-01-01): what counts in *Mentions* counts here, so the row below is this one's limit too, and the figures before this date are the older rule's. On 52 public papers and 29 concepts 22 concept–document pairs came and none went; Claude read the 22: the right word each time, one of them in a list the cut missed. Links went from 39 to 72 and nobody has read the new ones (`tests/eval/baselines/every_form_presence_2027-01-01.md`) |
| Mentions of a concept (ADR-059, 2027-01-01) | ⚠️ **right on the synthetic set, unmeasured on real papers** | `knowledge/mentions.py`, read when asked, nothing stored. 52 of 52 on the synthetic set, whose texts had been read when the rules were written. On 52 public papers Claude read a sample of what counted and saw no wrong word; nobody has labelled one. It counts plurals, broken words and a paper's own short forms, and the graph counts with it |
| Suggested concepts (ADR-080, 2027-01-01) | ⚠️ **a list to read, not a finding** | phrases that papers share and titles name, or that a paper spells out with a short form. Nothing is taken on by itself. How many a person would keep is not measured |
| Communities, co-occurrence edges | ✅ deterministic | Node A, seeded Louvain, idempotent |
| Graph coverage ("covers 30 of your 98 documents") | ✅ an honest count | numerator and denominator are both over the documents the library shows — deleted and archived ones excluded since 2026-09-17 (ROADMAP 54) |
| `thin_bridge` | ✅ **structural since KL1** | a bridge counts only when both sides keep ≥ 2 concepts, flagged on the smaller side. Before KL1 it flagged both ends of every bridge, naming the most-connected concept a thin bridge; all four on the working library were dead-end edges, and today's graph has **none** |
| `unsourced_claim` — shown as **"Uncited in answers"** | ⚠️ **about your answers, not the corpus** | the "claims" are sentences of the assistant's own answers that cite nothing, so the count moves with the model (`llama3.1:8b` 72% uncited, Haiku 21%) and with what you asked. KL1 stopped counting pieces that assert nothing (list lead-ins, headings, Sources blocks): 153 → 139 claim links over 8 concepts. The main remaining noise is a citation form the parser cannot read ("According to Source 6: file.pdf" — ROADMAP 90). Kept as a gap kind (user, 2026-09-17) |
| `under_connected` | ❌ **noise at small vocabularies** | measures graph degree, dominated by vocabulary sparsity, not corpus coverage. Hidden by default in the gap list |
| Stored gap rows | ⚠️ **can predate the graph** | a CLI skeleton rebuild does not rebuild gaps; on 2026-09-16 16 of 18 rows came from a build two graph versions old, rebuilt 2026-09-17 (17 rows, all current). Since 2026-12-24 the Graph tab says *The gap list was made from an older graph* and offers the Rebuild that refreshes both (ROADMAP 91). It compares graph versions, which move with concepts, links and years: a build that only moves a document from one concept to another keeps its version, and the notice stays away |
| Taxonomy placement (TX3 auto-propose) | ⚠️ **good enough to navigate with, not to count with** | measured three times (RG-015). **Documents, the labelled run of 2026-07-26:** 97 documents hand-labelled from the real publications, scored at division level — `llama3.1:8b`, the shipped default, 82% defensible / 70% exact on real titles against a 60% always-answer-the-majority baseline; `qwen3.5:9b` 87% defensible overall. The prompt carries title, authors and year only, so one salient title word can capture a placement (`SciRepEval` → Astronomical sciences). **Concepts:** the 13 graph concepts all plausible but coarse (2026-07-25: every retrieval concept under Machine learning); raw keyword rows about half wrong (2026-08-13, an alphabetical sample of 24, not a rate), so placement is offered for graph concepts only. The model's confidence did not separate right from wrong in any run: never ranked or thresholded on. A proposal stays a proposal until you accept it (*Proposed placements*, ROADMAP 51). One labeller, one library. **Not measured:** the precision of the domain-coverage gap kinds ADR-019 adds — `gaps.py` defines none yet |
| Wiki topics (`build_wiki`, CLI only) | ❌ **not a topic map of this library** | measured 2026-10-17 (RG-018): the default (cosine ≥ 0.90) puts 87 of 104 documents in one topic, whose note was written from a prompt a local model cut silently (KI-65; since 2026-10-18 a topic too large for one prompt is summarised from a fixed sample, 36 of those 87 papers, and its note says so); the concept-community path puts 75 in single-document topics, because the 13 graph concepts reach 29 documents. The default is kept; re-measured when the graph's vocabulary covers most of the library (`tests/eval/baselines/wiki_clustering_2026-10-17.md`) |
| Definition candidates (ADR-053, ROADMAP 93a) | ⚠️ **evidence, not a verdict** | a passage is quoted verbatim with its page; its grade is a spelled-out rule (the author coins or names the term, or a definition-shaped sentence opens with it = `strong`). On the user's labels (69 candidates, grade hidden) 8 of 13 `strong` candidates could carry a definition (95% interval 36–82%), and a definition-shaped *claim* ("… is an excellent technique") grades as strong as a definition — read the reasons. A first mention is not a candidate since 2026-09-22 (it defined the term 3 times in 45); it shows as *how your library uses it*. Nothing is chosen for you (`tests/eval/baselines/definition_labels_2026-09-22.md`). Stored for concepts only since ADR-054: a term shows the sentences when you look, and keeps none |
| Term signals in the concept panel (ROADMAP 93, 2026-10-17) | ⚠️ **right in their sentence, not library-wide** | read from body prose, no model, nothing stored. On the user's answers a short or long form offered beside a label was right in its sentence 44 of 44 times (95% interval 0.92–1.00), and "et al." after half or more of the mentions named a cited author 5 of 5 times; names cited alone are missed (`sporns`). A short form can mean other things in other papers (`SC`, `DNNs`), so an offer is evidence for one paper. The places shown for a label no sentence uses are looked up the keyword extractor's way, not counted as uses. The word beside a label is not shown: it could not be judged as asked (`tests/eval/baselines/term_signals_2026-10-14.md`) |
| Concept merges (`curate_concepts --dedup --apply`) | ⚠️ **safe, but not a duplicate detector** | since 2026-09-17 a merge moves placements, triage and surface forms to the survivor, is recorded, and `--undo-merge` splits it back. But no cosine threshold separates duplicates from narrower terms on labels: SPECTER2 at 0.85 would merge 354 of 357; bge-base at 0.85 gives 34 pairs, ~7 of them duplicates by a first reading (`tests/eval/baselines/concept_merge_cosine_2026-09-17.md`). Read the dry run; the hand score is ROADMAP 53 (3). Since ADR-054 the pass reads concepts only; `--include-terms` reads every row and cannot be applied |
| **`contested` / `superseded_trend`** | ❌ **NOT A CORPUS MEASUREMENT (KI-33)** — **withheld from the UI since v0.4.1**, labelled `contested? (experimental)` where opted in | see below |

### The `contested` failure, in one paragraph

`contested` is derived from **Node-B stance**, and Node B is handed *concept labels and a numbered
pair list — never the document text* it is asked to judge "the apparent framing" of. Its label set
has **no neutral option**, so every co-occurring pair is forced onto a four-way scale of which two
values count as opposing. And its verdict **moves with the pair's index in the list**: one document,
same 17 pairs, temperature 0, varying only position → four different verdicts crossing the
supporting/opposing boundary. Because pair-list length grows with a document's concept count,
densely-covered fields produce long lists, deep indices and "disagreement", while sparse fields
produce one-pair prompts and "supports" — which is exactly the measured confound (**7 of 9** concepts
contested in Machine learning + Data management, **0 of 4** outside).

Measured: [`node_b_stance_validity_2026-08-02.md`](../tests/eval/baselines/node_b_stance_validity_2026-08-02.md) ·
[`contested_density_2026-08-02.md`](../tests/eval/baselines/contested_density_2026-08-02.md).
Filed: **KI-33**. Options for the surface: **ADR-040**. Options for Node B itself: **ADR-041**.

**And note what the failure was not.** For two weeks the record (RG-019, ADR-027) said the cause was
a threshold firing at one disputing document. Measured, that threshold moves density 53.3% → 53.0%.
The prescribed fix was inert; the real defect was one layer down, in an input nobody had checked.

**Contained in v0.4.1 (2026-08-03), reversibly.** `EPISTEMICS_MARKERS_ENABLED` now defaults **false**
(the answer-layer chips), and `SourceEvaluation.svelte`'s coverage + `superseded` chips are commented
out with the reason at the line — markup and CSS together, so restoring is one contiguous uncomment.
**All three coverage values are withheld, not just `contested`:** `ns` and `nc` both come from
`stance_by_doc`, so `corroborated` and `unique` inherit the same defect. The strip keeps the parts
that are sound — document year, relevance score, graph freshness. Nothing was deleted; the wire
field and read model are intact, and `EPISTEMICS_MARKERS_ENABLED=true` opts back in.

---

## 6b. State of play against the goal (reviewed 2026-08-03)

The goal decomposes into five capabilities. Mapping the built components onto them shows where the
layer is strong and where it is absent:

| capability | state |
|---|---|
| **C1 — which claims are unsubstantiated** | ⚠️ **working on the answer path, not reused per concept.** `AnswerClaim` + `weakly grounded`/`unsupported` are sound; `unsourced_claim` is real but ~33% contaminated |
| **C2 — classify knowledge per concept** | ❌ **invalid** — depends on Node-B stance (KI-33). Also a unit mismatch: today's epistemics classifies *edges*, the goal asks for *concepts*. ADR-041 option 6 (re-base it on "the claim layer") is **not buildable as written**: the only claims in the tree are the assistant's answer sentences, which measure query history × model, not the corpus. **Closed 2026-10-18 (KL1b, ADR-041 amendment):** no separate status is built — the gap list (`single_source`, `isolated`, "Uncited in answers") is the per-concept classification; disagreement stays KL3 |
| **C3 — expose gaps** | ✅ **well covered** — `single_source` is the graded true positive; graph, ego view, gap list + triage all shipped |
| **C4 — acquisition direction** *("for subject X, go read Y")* | ❌ **no sound implementation anywhere.** Every built detector looks *inward* at the corpus; ADR-004 deferred the outward reach as Tier-2b and ADR-032 is still a stub |
| **C5 — research navigation** | ✅ mostly — graph, Connections, taxonomy view. ❌ the **per-document map** (MM1–MM3, PR-G2c) is planned, gated on ADR-030, never built |

**Two findings worth carrying out of that table.**

1. **C4 is the goal's operative capability and it is the biggest gap.** *"Should find more resources
   and documents"* requires a representation of what lies outside the corpus. Nothing built provides
   one. Fixing the inward detectors does not close this.
2. **The one suggestion engine runs on the one detector graded noise.** `gap_suggest` — the closest
   thing to C4 in the tree — fires one LLM call per **`under_connected`** concept, the kind RG-014
   graded ❌ noise, while **`single_source`**, the kind it graded *"the product thesis"*, gets no
   suggestion pass at all. Re-pointing it is the cheapest real progress toward the goal.

**The plan** — phased so nothing is built on top of something that lies — is in
`docs/archive/local/PLAN_2026-08-03_knowledge-layer-to-goal.md` (local-only, ADR-029; archived 2026-11-02, its open parts carried into the live plan), and its work items are
mirrored as ROADMAP rows **KL1–KL4**.

---

## 7. Running it

```bash
uv run --no-sync python -m scripts.build_concept_skeleton --apply --enrich
```

`--apply` without `--enrich` **wipes** Node-B annotations. Node B defaults to **local Ollama
explicitly** (`CONCEPT_SKELETON_LLM_PROVIDER`), never inheriting `LLM_PROVIDER` — that is the KI-4
credit-leak guard, and it applies to every enrichment runner.

```bash
uv run --no-sync python -m scripts.build_concept_suggestions   # dry run; the app's Suggested concepts
```

Three passes ask a model once per thing, so they grow with the library: Node B once per document that
joins two linked concepts, `build_gaps --suggest` once per under-connected concept, `build_wiki` once
per topic. Each prints the number of calls before the first one, and without `--apply` prints it and
asks nothing (KI-19); for Node B that count reads the last stored build. None has a limit.

```bash
uv run --no-sync python -m scripts.measure_contested_density
uv run --no-sync python -m scripts.validate_node_b_stance --replay --positions
```

Both are read-only and free; the second is Ollama-only by construction.

---

## 8. The decisions behind this, in reading order

| ADR | What it settled |
|---|---|
| [ADR-004](decisions/ADR-004-gap-detection-layer.md) | gap detection = deterministic floor + quarantined stochastic ceiling; the north star |
| [ADR-008](decisions/ADR-008-concept-skeleton-r5-decision-run.md) | Node A: co-occurrence K=2, validated; its presence rule (the forms as written) replaced by ADR-059's |
| [ADR-015](decisions/ADR-015-tag-families-over-concept-vocabulary.md) | one `Concept` table, no second vocabulary |
| [ADR-017](decisions/ADR-017-concept-graph-ui-boundaries.md) | the graph UI is read-only; one write surface |
| [ADR-018](decisions/ADR-018-graph-vocabulary-scope.md) | `graph_include` opt-in scoping |
| [ADR-027](decisions/ADR-027-epistemics-surfacing-split.md) | assessment always-on (strip) vs influence opt-in (answer layer) |
| [ADR-028](decisions/ADR-028-concept-taxonomy-polyhierarchy-skos.md) | the curated SKOS taxonomy layer |
| [ADR-040](decisions/ADR-040-contested-is-a-surface-not-a-threshold.md) | `contested` is not a threshold problem; its input is invalid |
| [ADR-041](decisions/ADR-041-node-b-stance-rebuild-or-retire.md) | rebuild Node-B stance with evidence, or retire it |
| [ADR-059](decisions/ADR-059-every-mention-of-a-concept-is-found-in-all-its-forms.md) | every mention, and how each was found |
| [ADR-080](decisions/ADR-080-concepts-are-suggested-from-the-papers-own-words.md) | concepts are suggested from the papers' own words, and a person takes them on |
