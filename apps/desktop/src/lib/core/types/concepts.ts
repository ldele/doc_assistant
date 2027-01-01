// TypeScript mirror of the desktop-API payloads (apps/api/models/concepts.py).
// Keep in sync with the pydantic models — this is the wire contract; a change to the
// model and a change here belong in the same commit (apps/desktop/CLAUDE.md).
//
// Concept graph + gaps (ADR-017). ONE id space: every id here is a concept UUID.
// Mirrors apps/api/models/concepts.py.

// Concept graph (docs/specs/feature-concept-graph.md, ADR-017; PR-G1 serves it, PR-G2a renders it).
// Mirrors apps/api/models/concepts.py::ConceptGraph*Payload / Gap / staleness — ONE id space: every id here
// is a Concept UUID; `label` rides only on the node (the UUID-vs-label mismatch was KI-15).
export interface ConceptGraphNode {
  id: string
  label: string
  doc_ids: string[]
  degree: number
  community: number
  // How the library writes the label when it writes it in a case (`dIN`, `Cre`) — show this,
  // never edit `label` (ADR-053 decision 3). Absent/null for a lower-case written form.
  written?: string | null
  // ADR-054: `doc_ids` is presence, counted through exact forms. These are the documents only a
  // form the user marked *broad* reaches, and the names of those forms — shown beside the
  // document count, never added to it. Absent on a payload from an older API.
  broad_doc_ids?: string[]
  broad_forms?: string[]
  // ROADMAP 95: the documents whose reference list names the concept, in `doc_ids` or not. A cited
  // title is not the document's own text: shown apart, never added to the document count.
  reference_mentions?: ReferenceMentions[]
}
export interface ReferenceMentions {
  document_id: string
  n_mentions: number
}
// `relation` is the deferred Node-B stance annotation — `null` on every edge until that pass runs,
// so a renderer must not imply agreement/disagreement it does not have. Weights span a narrow
// 2.377–2.949 (nearly flat) — do not lean on them for thickness.
export interface ConceptGraphEdge {
  source: string
  target: string
  provenance: string[]
  weight: number
  n_cooccurrence_chunks: number
  relation: string | null
}
// `id` is POSITIONAL, not identity — it renumbers when the vocabulary changes. Never persist a
// preference against it.
export interface ConceptCommunity {
  id: number
  label: string
  node_ids: string[]
  size: number
}
// A detected corpus gap (ADR-004), anchored to `concept_id`. `status` is the raw row value; a
// user's triage lives in its own override sidecar (ADR-017 C1, PR-G2b), so it is not resolved here.
export type GapKind =
  | 'isolated'
  | 'single_source'
  | 'thin_bridge'
  | 'under_connected'
  | 'unsourced_claim'
  | 'citation_missing'
  | 'suggested_link'
  | 'suggested_concept'
  | 'thin_area'

export interface Gap {
  concept_id: string
  tier: string
  determinism: string
  kind: GapKind
  fact_ids: string[]
  rating: number | null
  status: string
}
export type GapStatus = 'surfaced' | 'promoted' | 'dismissed'
// One gap for the first-class gap list (E5). Mirrors apps/api/models/concepts.py::GapListItemPayload — a
// gap with its concept `label` resolved server-side and the *effective* triage status (a user
// override wins; ADR-017 C1). Distinct from `Gap` (which rides inside the graph payload and joins
// labels by node id).
export interface GapListItem {
  concept_id: string
  label: string
  // The label as the library writes it when it writes it in a case — shown instead (ADR-054).
  written?: string | null
  kind: GapKind
  tier: string
  determinism: string
  fact_ids: string[]
  rating: number | null
  status: GapStatus
}
// The skeleton is a build artifact and the Manage-keywords view writes Concept rows live, so drift
// is structural, not a defect: the UI reports it and offers a rebuild (never auto-rebuilds).
export type FormChangeKind =
  | 'renamed'
  | 'added'
  | 'added_broad'
  | 'removed'
  | 'now_broad'
  | 'now_exact'
// One change to a concept's name or forms since the build (KI-68). `form` is the form, or for
// `renamed` the concept's name now: the node keeps the name the graph was built with.
export interface FormChange {
  change: FormChangeKind
  form: string
}
export interface GraphStaleness {
  stale: boolean
  n_concepts_in_db: number
  n_concepts_in_skeleton: number
  added_labels: string[]
  removed_ids: string[]
  /**
   * Documents the graph cites that the library can no longer resolve — the *corpus* half of
   * staleness, where the two above watch the vocabulary. A document whose identity moved leaves a
   * reference nothing can render, and before this the view printed the raw id in the title slot.
   */
  missing_document_ids: string[]
  n_documents_in_skeleton: number
  /**
   * The library's size. Pairs with `n_documents_in_skeleton` to state **coverage** — deliberately
   * not phrased as "documents not yet in the graph", which would point at a rebuild that changes
   * nothing: a document appears once it mentions a concept in the graph vocabulary.
   */
  n_documents_in_library: number
  /**
   * Concepts whose name or forms changed since the build (ADR-054): a form added, removed, or
   * marked exact or broad the other way. Their counts are the old forms' counts until a rebuild.
   * Empty for a graph built before forms were recorded: it has nothing to compare.
   */
  forms_changed_ids?: string[]
  /**
   * `false` for a graph built before forms were recorded. It cannot tell whether a name or form
   * changed, so the view says that and offers the rebuild that starts the record.
   */
  forms_recorded?: boolean
  /** What changed about each of `forms_changed_ids`. A graph built before the forms themselves were
   *  recorded names the concept there and has no entry here. */
  form_changes?: { concept_id: string; changes: FormChange[] }[]
  /** `false` for a graph built when a mention in a reference list still counted as presence. */
  reference_lists_apart?: boolean
  /** `false` for a graph that counted only the forms given; a rebuild counts every form (ADR-059). */
  every_form_counted?: boolean
  /** Documents the library gained, and documents read again, since the build. Counted against what
   *  the build read, so a document that names no concept is not called unseen. */
  n_documents_added?: number
  n_documents_changed?: number
  /** `false` for a graph built before the documents it read were recorded. */
  documents_recorded?: boolean
}
export interface ConceptGraph {
  graph_version: string
  nodes: ConceptGraphNode[]
  edges: ConceptGraphEdge[]
  communities: ConceptCommunity[]
  gaps: Gap[]
  staleness: GraphStaleness
  /** Computed gaps made from another graph than this one (ROADMAP 91). Above 0, the gap list is
   *  behind the graph beside it. Suggested gaps are never counted: they outlive a rebuild. */
  n_gaps_from_another_graph?: number
}
// `chunk_keys` are ADR-4 composite `"{document_id}:p{parent_index}"` — the navigation payload that
// takes the ego view from a concept down to the chunks that mention it.
export interface ConceptPresence {
  document_id: string
  chunk_keys: string[]
  n_mentions: number
}
// Rebuild is a 202 + poll job (ADR-017 B1), mirroring /api/ingest. `graph_version` is set once the
// worker finishes; `message` carries the error text when `state === 'error'`.
export interface GraphRebuildStatus {
  state: 'idle' | 'running' | 'done' | 'error'
  graph_version: string | null
  message: string | null
}
