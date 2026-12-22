// What the Graph tab opens on (interface review item 14): a drawn graph, never an empty pane that
// asks for a choice. Pure, so it is tested under node:test; `graph.svelte.ts` applies it.

import type { ConceptGraphNode } from '../core/types/concepts.ts'

type Node = Pick<ConceptGraphNode, 'id' | 'label' | 'degree' | 'doc_ids'>

/** The concept to open on: the last one the person picked while it is still on the graph, else the
 *  best connected one. `chosen` is true when the app picked it, so the panel can say why. Null
 *  only for a graph without concepts. Ties go to the concept in more documents, then by name, so
 *  the same graph always opens the same way. */
export function openingConcept(nodes: Node[], lastId: string | null): { id: string; chosen: boolean } | null {
  if (lastId !== null && nodes.some((n) => n.id === lastId)) return { id: lastId, chosen: false }
  let best: Node | null = null
  for (const n of nodes) if (best === null || before(n, best)) best = n
  return best === null ? null : { id: best.id, chosen: true }
}

function before(a: Node, b: Node): boolean {
  if (a.degree !== b.degree) return a.degree > b.degree
  if (a.doc_ids.length !== b.doc_ids.length) return a.doc_ids.length > b.doc_ids.length
  return a.label.localeCompare(b.label, 'en') < 0
}

interface GraphStop {
  mode: string
  graphId: string | null
  /** A term that is not on the graph is shown, so the stop is not an empty one. */
  term: { id: string } | null
}

/** Whether `next` only fills in the concept of a Graph stop that had none yet. The history then
 *  replaces that stop instead of adding one: Back would return to an empty Graph, which fills
 *  itself again, and the person could never get past it. */
export function fillsGraphStop(top: GraphStop, next: GraphStop): boolean {
  return top.mode === 'graph' && next.mode === 'graph' && top.graphId === null && top.term === null && next.graphId !== null
}
