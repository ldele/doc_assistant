// Taxonomy-view state (docs/specs/feature-taxonomy-view.md, ADR-028 2b).
//
// A `.svelte.ts` **rune** module (reactive `$state`), deliberately sitting beside the plain
// `taxonomy.ts` next to it: that one is pure tree-shaping and is unit-tested under `npm test`,
// this one needs the Svelte compiler and cannot be. The extension is the marker — keep the pure
// logic in `taxonomy.ts` so it stays testable (apps/desktop/CLAUDE.md).
//
// Taxonomy.svelte is a dumb renderer; this module owns the data. Every mutation is
// write-then-refetch: the server owns counts + acyclicity, so the tree is never patched by hand.
//
// Cross-domain bit that stays in App.svelte: opening the modal also lazy-loads the *document*
// list (for the attach picker). App wraps `openTaxonomy` to do that first.

import {
  addHierarchyEdge,
  attachDocumentField,
  detachDocumentField,
  getConceptGraph,
  getFieldDetail,
  getProposals,
  getTaxonomy,
  removeHierarchyEdge,
} from '../core/api'
import type {
  FieldDetail,
  HierarchyEdgeRequest,
  LabelledOption,
  ProposedEdge,
  TaxonomyView,
} from '../core/types'
import { graph } from '../graph/graph.svelte'
import { shownLabel } from '../graph/labels'

export const taxonomy = $state({
  open: false,
  view: null as TaxonomyView | null,
  fieldDetail: null as FieldDetail | null,
  /** The attach picker's vocabulary (concept id → label). */
  concepts: [] as LabelledOption[],
  /** Preselected concept when opened from a graph node's "Place" action. */
  focusConceptId: null as string | null,
  /** Auto-proposed edges awaiting accept-or-delete (ADR-028 D8). `is_a` proposals live only
   *  here — they hang under no field, so the field detail cannot show them. */
  proposals: [] as ProposedEdge[],
  loading: false,
  error: null as string | null,
  /** Whether any field is loaded. Taxonomy's doors (the Graph rail's row and a concept's Place)
   *  show only when it is `true`, since behind them is otherwise an empty forest (interface review
   *  item 9); a new library has none, so they wait for the answer rather than flash and vanish.
   *  `null` until the engine has said. */
  hasFields: null as boolean | null,
  /** The check could not be made: the doors show, as they did before it existed. */
  fieldsUnknown: false,
})

/** Whether Taxonomy's doors show. */
export function taxonomyDoors(): boolean {
  return taxonomy.hasFields === true || taxonomy.fieldsUnknown
}

/** Ask once a Graph visit whether the forest has fields. Fields only arrive (no route removes the
 *  trunk), so a `true` is kept. */
export async function checkTaxonomyFields(): Promise<void> {
  if (taxonomy.hasFields === true) return
  try {
    const view = await getTaxonomy()
    taxonomy.hasFields = view.fields.length > 0
    taxonomy.fieldsUnknown = false
  } catch {
    taxonomy.fieldsUnknown = true
  }
}

// NB: a default-valued param, not `focusConceptId?: string` — the `<script lang="ts">` transform
// strips the type annotation but leaves the `?`, emitting invalid JS. svelte-check type-checks the
// source and misses it; it only breaks at runtime. Keep optional params defaulted.
export async function openTaxonomy(focusConceptId: string | null = null): Promise<void> {
  taxonomy.open = true
  taxonomy.focusConceptId = focusConceptId
  taxonomy.error = null
  taxonomy.fieldDetail = null
  void ensureTaxonomyConcepts()
  void refreshProposals()
  taxonomy.loading = true
  try {
    taxonomy.view = await getTaxonomy()
    taxonomy.hasFields = taxonomy.view.fields.length > 0
  } catch (e) {
    taxonomy.error = e instanceof Error ? e.message : String(e)
  } finally {
    taxonomy.loading = false
  }
}

export function closeTaxonomy(): void {
  taxonomy.open = false
  taxonomy.focusConceptId = null
}

// The attach picker's vocabulary = the graph nodes (spec ledger #7 — 2a serves no concept list).
// Reuse the already-loaded graph when present, else fetch it. On failure the picker stays empty.
export async function ensureTaxonomyConcepts(): Promise<void> {
  if (taxonomy.concepts.length > 0) return
  try {
    const g = graph.data ?? (await getConceptGraph())
    // The picker lists a concept under the name the library writes it by (ADR-054), as the graph
    // it came from does; the id is what an attach sends.
    taxonomy.concepts = (g?.nodes ?? []).map((n) => ({ id: n.id, label: shownLabel(n) }))
  } catch {
    // leave empty — attach-concept just has nothing to offer
  }
}

/** Re-read the proposal list. Failure leaves the previous list — a stale review list is worth
 *  more than an empty one, and every accept/reject is re-validated by the server anyway. */
export async function refreshProposals(): Promise<void> {
  try {
    taxonomy.proposals = await getProposals()
  } catch {
    // keep the prior list
  }
}

export async function selectTaxonomyField(fieldId: string): Promise<void> {
  try {
    taxonomy.fieldDetail = await getFieldDetail(fieldId)
  } catch (e) {
    taxonomy.error = e instanceof Error ? e.message : String(e)
  }
}

// Write-then-refetch: re-pull the view + the open field's detail after every mutation rather than
// patching the tree by hand (mirrors the folder handlers).
export async function reloadTaxonomy(): Promise<void> {
  try {
    taxonomy.view = await getTaxonomy()
  } catch {
    // keep the prior view
  }
  await refreshProposals()
  const id = taxonomy.fieldDetail?.id
  if (id !== undefined) {
    try {
      taxonomy.fieldDetail = await getFieldDetail(id)
    } catch {
      // keep the prior detail
    }
  }
}

async function mutate(op: () => Promise<unknown>): Promise<void> {
  taxonomy.error = null
  try {
    await op()
  } catch (e) {
    taxonomy.error = e instanceof Error ? e.message : String(e)
    return
  }
  await reloadTaxonomy()
}

export function taxonomyAddEdge(body: HierarchyEdgeRequest): Promise<void> {
  return mutate(() => addHierarchyEdge(body))
}
export function taxonomyRemoveEdge(body: HierarchyEdgeRequest): Promise<void> {
  return mutate(() => removeHierarchyEdge(body))
}
export function taxonomyAttachDocument(docId: string, fieldId: string): Promise<void> {
  return mutate(() => attachDocumentField(docId, fieldId))
}
export function taxonomyDetachDocument(docId: string, fieldId: string): Promise<void> {
  return mutate(() => detachDocumentField(docId, fieldId))
}
