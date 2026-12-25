// Taxonomy-view state (docs/specs/feature-taxonomy-view.md, ADR-028 2b).
//
// A `.svelte.ts` **rune** module (reactive `$state`), deliberately sitting beside the plain
// `taxonomy.ts` next to it: that one is pure tree-shaping and is unit-tested under `npm test`,
// this one needs the Svelte compiler and cannot be. The extension is the marker — keep the pure
// logic in `taxonomy.ts` so it stays testable (apps/desktop/CLAUDE.md).
//
// Taxonomy.svelte is a dumb renderer; this module owns the data. An edit of the user's own is
// write-then-refetch: the server owns counts + acyclicity, so the tree is never patched by hand.
// Answering a proposal is the exception, being a click repeated down a list of any length: the row
// leaves here once the engine has accepted the write, and the tree is read again after the last one
// (KI-81).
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
  ProposalRef,
  TaxonomyView,
} from '../core/types'
import { graph } from '../graph/graph.svelte'
import { shownLabel } from '../graph/labels'
import {
  type ProposalList,
  proposalKey,
  withPage,
  withReviewedMember,
  withoutProposal,
} from './taxonomy'

export const taxonomy = $state({
  open: false,
  view: null as TaxonomyView | null,
  fieldDetail: null as FieldDetail | null,
  /** The attach picker's vocabulary (concept id → label). */
  concepts: [] as LabelledOption[],
  /** Preselected concept when opened from a graph node's "Place" action. */
  focusConceptId: null as string | null,
  /** Auto-proposed edges awaiting accept-or-delete (ADR-028 D8): the pages read so far, and how
   *  many there are in all. `is_a` proposals live only here — they hang under no field, so the
   *  field detail cannot show them. `null` until the engine has answered once. */
  proposals: null as ProposalList | null,
  /** A page of them is being read. */
  proposalsLoading: false,
  /** The last read of them failed: what is listed stays, and may be behind. */
  proposalsFailed: false,
  /** The proposals whose answer is on its way to the engine, by `proposalKey`. */
  reviewing: [] as string[],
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

const PAGE = 50
// The most rows the engine serves in one page (its route's own bound).
const PAGE_MAX = 200
// Rows left before the next page is asked for: a person answering down the list never meets its end.
const READ_AHEAD = 15

// A page read while an answer is on its way holds counts from before or after it, and nothing in the
// page says which. So a read waits for the answers under way, and starts again if one began since.
const answers = new Set<Promise<void>>()
let answersStarted = 0

/** Read a page: the next one, or the first again. Failure leaves the previous list — a stale
 *  review list is worth more than an empty one, and the engine checks every answer anyway. */
async function readProposals(from: 'next' | 'start'): Promise<void> {
  if (taxonomy.proposalsLoading) return
  taxonomy.proposalsLoading = true
  try {
    for (;;) {
      await Promise.all(answers)
      const seen = answersStarted
      const list = from === 'next' ? taxonomy.proposals : null
      const limit = Math.min(PAGE_MAX, Math.max(PAGE, taxonomy.proposals?.rows.length ?? 0))
      const page = await getProposals(list?.cursor ?? null, list === null ? limit : PAGE)
      if (seen !== answersStarted) continue
      taxonomy.proposals = withPage(list, page)
      taxonomy.proposalsFailed = false
      return
    }
  } catch {
    taxonomy.proposalsFailed = true
  } finally {
    taxonomy.proposalsLoading = false
  }
}

/** Read the review list from its start. */
export function refreshProposals(): Promise<void> {
  return readProposals('start')
}

/** The next page, or the first when none could be read. */
export function moreProposals(): Promise<void> {
  return readProposals(taxonomy.proposals === null ? 'start' : 'next')
}

/** Accept a proposal (a curated write of the same link, which the engine promotes in place) or
 *  reject it (the delete). Once the engine has it, the row leaves the list and the open field shows
 *  it. If the engine refuses, the row stays, with the reason, and the list is read again: what it
 *  offered may no longer be there to answer. */
export async function reviewProposal(p: ProposalRef, accept: boolean): Promise<void> {
  const key = proposalKey(p)
  if (taxonomy.reviewing.includes(key)) return
  taxonomy.reviewing = [...taxonomy.reviewing, key]
  taxonomy.error = null
  let refused = false
  const answer = (async () => {
    try {
      if (p.source_kind === 'document') {
        await (accept ? attachDocumentField : detachDocumentField)(p.source_id, p.target_id)
      } else {
        const edge = { source_id: p.source_id, target_id: p.target_id, type: p.type }
        await (accept ? addHierarchyEdge : removeHierarchyEdge)(edge)
      }
      if (taxonomy.proposals) taxonomy.proposals = withoutProposal(taxonomy.proposals, p)
      if (taxonomy.fieldDetail)
        taxonomy.fieldDetail = withReviewedMember(taxonomy.fieldDetail, p, accept)
    } catch (e) {
      refused = true
      taxonomy.error = e instanceof Error ? e.message : String(e)
    }
  })()
  answersStarted += 1
  answers.add(answer)
  await answer
  answers.delete(answer)
  taxonomy.reviewing = taxonomy.reviewing.filter((k) => k !== key)
  if (refused) {
    await refreshProposals()
    return
  }
  recountSoon()
  const list = taxonomy.proposals
  if (list?.cursor && list.rows.length < READ_AHEAD) void moreProposals()
}

// The forest's counts and the open field's totals: read once the clicks pause, not after each.
const RECOUNT_DELAY_MS = 800
let recount: ReturnType<typeof setTimeout> | null = null
function recountSoon(): void {
  if (recount !== null) clearTimeout(recount)
  recount = setTimeout(() => {
    recount = null
    if (taxonomy.open) void reloadForest()
  }, RECOUNT_DELAY_MS)
}

export async function selectTaxonomyField(fieldId: string): Promise<void> {
  try {
    taxonomy.fieldDetail = await getFieldDetail(fieldId)
  } catch (e) {
    taxonomy.error = e instanceof Error ? e.message : String(e)
  }
}

// The forest and the open field, read again.
async function reloadForest(): Promise<void> {
  try {
    taxonomy.view = await getTaxonomy()
  } catch {
    // keep the prior view
  }
  const id = taxonomy.fieldDetail?.id
  if (id !== undefined) {
    const seen = answersStarted
    try {
      const detail = await getFieldDetail(id)
      // Not over another field selected meanwhile, nor over an answer given meanwhile.
      if (taxonomy.fieldDetail?.id === id && seen === answersStarted) taxonomy.fieldDetail = detail
    } catch {
      // keep the prior detail
    }
  }
}

// Write-then-refetch: re-pull the view + the open field's detail after every edit of the user's own
// rather than patching the tree by hand (mirrors the folder handlers). The review list too: placing
// a proposed member by hand promotes its row.
async function reloadTaxonomy(): Promise<void> {
  await Promise.all([reloadForest(), refreshProposals()])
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
