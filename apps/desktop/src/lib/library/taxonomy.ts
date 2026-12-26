// Taxonomy tree-shaping (docs/specs/feature-taxonomy-view.md, ADR-028 increment 2b, T2). Pure by
// design so it is exercised by `npm test` (node:test) — Taxonomy is a dumb renderer, App owns
// the data. Turns the flat field list the API serves into ordered display rows.
//
// The taxonomy is a DAG, not a tree: a field may have several parents (ADR-028 D1), so it renders
// under EACH of them — the DAG is displayed as a tree with repeats, nothing orphaned or deduped. A
// diamond (a field reached by two paths) terminates on its own; the guard below is only for a
// corrupt DB that somehow holds a cycle (the backend's 409 on write is the real invariant).
import type {
  FieldDetail,
  ProposalCounts,
  ProposalRef,
  Proposals,
  ProposedEdge,
  TaxonomyField,
  TaxonomyView,
} from '../core/types'

export interface TaxonomyRow {
  field: TaxonomyField
  depth: number // 0 at the roots (divisions), +1 per level
  hasChildren: boolean
}

/** Flatten the field DAG into ordered rows (root order, then each field's `child_ids` order). A
 *  poly-parented field appears once per parent, its subtree expanded each time. The guard is the
 *  set of ancestors on the CURRENT path (not a global visited set — that would suppress the second
 *  expansion and break render-under-both); it fires only if a child is already its own ancestor,
 *  i.e. a cycle, and truncates there instead of recursing forever. */
export function buildForest(view: TaxonomyView): TaxonomyRow[] {
  const byId = new Map<string, TaxonomyField>()
  for (const f of view.fields) byId.set(f.id, f)

  const rows: TaxonomyRow[] = []
  const path = new Set<string>() // ancestors of the node being visited; backtracked on exit

  const walk = (id: string, depth: number): void => {
    const field = byId.get(id)
    if (field === undefined) return // a dangling id in roots/child_ids — skip, never throw
    if (path.has(id)) return // this id is its own ancestor: a cycle — truncate (corrupt DB only)
    rows.push({ field, depth, hasChildren: field.child_ids.length > 0 })
    path.add(id)
    for (const childId of field.child_ids) walk(childId, depth + 1)
    path.delete(id)
  }

  for (const rootId of view.roots) walk(rootId, 0)
  return rows
}

// ---------- the review list (KI-81) ----------
//
// The engine serves it a page at a time and a review is one row, so a click takes that row out here
// instead of asking for everything again.

export interface ProposalList {
  rows: ProposedEdge[] // the pages read so far, less what was reviewed since
  counts: ProposalCounts // of the whole list
  cursor: string | null // where the next page starts; null when every row is here
}

export function proposalKey(p: ProposalRef): string {
  return `${p.source_id}:${p.target_id}:${p.type}`
}

export function proposalTotal(counts: ProposalCounts): number {
  return counts.n_is_a + counts.n_in_field + counts.n_documents
}

/** A page added to the rows before it. The counts are the page's: they are the newer. */
export function withPage(list: ProposalList | null, page: Proposals): ProposalList {
  const before = list?.rows ?? []
  const known = new Set(before.map(proposalKey))
  return {
    rows: [...before, ...page.proposals.filter((p) => !known.has(proposalKey(p)))],
    counts: { n_is_a: page.n_is_a, n_in_field: page.n_in_field, n_documents: page.n_documents },
    cursor: page.next_cursor,
  }
}

/** The list once `p` is accepted or rejected. A row not read yet leaves the counts all the same:
 *  a proposal can be answered from its field too, wherever it stands in the list. */
export function withoutProposal(list: ProposalList, p: ProposalRef): ProposalList {
  const key = proposalKey(p)
  const kind: keyof ProposalCounts =
    p.type === 'is_a' ? 'n_is_a' : p.source_kind === 'document' ? 'n_documents' : 'n_in_field'
  return {
    ...list,
    rows: list.rows.filter((r) => proposalKey(r) !== key),
    counts: { ...list.counts, [kind]: Math.max(0, list.counts[kind] - 1) },
  }
}

/** An open field's detail once a proposal on it is answered: accepted, the member is the user's
 *  own; rejected, it is gone. Its totals are the engine's to recount, narrower fields included. */
export function withReviewedMember(
  detail: FieldDetail,
  p: ProposalRef,
  accepted: boolean,
): FieldDetail {
  if (p.type !== 'in_field' || p.target_id !== detail.id) return detail
  const side = p.source_kind === 'document' ? 'documents' : 'concepts'
  const members = accepted
    ? detail[side].map((m) => (m.id === p.source_id ? { ...m, origin: 'curated' as const } : m))
    : detail[side].filter((m) => m.id !== p.source_id)
  return { ...detail, [side]: members }
}

/** How many of each kind, always all three: a kind with none is part of the answer (KI-69). */
export function proposalKinds(counts: ProposalCounts): string {
  const n = (value: number) => value.toLocaleString('en-US')
  return (
    `Concepts as a kind of another: ${n(counts.n_is_a)} · ` +
    `Concepts in a field: ${n(counts.n_in_field)} · ` +
    `Documents in a field: ${n(counts.n_documents)}`
  )
}
