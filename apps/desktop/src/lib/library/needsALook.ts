// *Needs a look* and the offer to read older papers again (ROADMAP 127,
// docs/wireframes/needs-a-look.md): the counts and the words. Pure, tested under node:test; the
// findings' own sentences are the server's.

import type { FieldCheck, LookAction, LookedDocument } from '../core/types/needsALook.ts'

/** What *It's fine* is said of: a finding, or a field to check. */
export interface Settled {
  kind: string
  finding: string
}

/** One finding's name on this screen, to remember that it was just called fine. */
export function lookKey(documentId: string, f: Settled): string {
  return `${documentId} ${f.kind} ${f.finding}`
}

/** How many papers still need a look: not the ones whose every finding was just called fine. */
export function looksLeft(documents: LookedDocument[], fine: ReadonlySet<string>): number {
  return documents.filter((d) => d.findings.some((f) => !fine.has(lookKey(d.document_id, f)))).length
}

/** How many of these papers still have a field to check. `inScope`: the papers of the open folder. */
export function toCheckLeft(
  metadata: { document_id: string; fields: FieldCheck[] }[],
  fine: ReadonlySet<string>,
  inScope: (documentId: string) => boolean = () => true,
): number {
  return metadata.filter(
    (m) => inScope(m.document_id) && m.fields.some((f) => !fine.has(lookKey(m.document_id, f))),
  ).length
}

/** The button that settles a finding, and its hover text. */
export const LOOK_BUTTONS: Record<LookAction, { label: string; tip: string }> = {
  pages: { label: 'Look at the pages', tip: 'Open the paper itself beside its page' },
  metadata: { label: 'Edit metadata…', tip: 'Write the title, authors or year yourself; a re-run keeps what you write' },
  report: { label: 'See why…', tip: 'Open what each part of the last re-run did' },
  check: { label: 'Read it', tip: 'Go to that text on the paper’s page' },
  mark: { label: 'Mark it again…', tip: 'Show the app where the list is in this version of the PDF' },
  health: { label: 'See why', tip: 'Go to what was measured, on the paper’s page' },
}

/** "28 papers were read by an older version of Provenote" */
export function olderTitle(n: number): string {
  return `${n.toLocaleString('en-US')} ${n === 1 ? 'paper was' : 'papers were'} read by an older version of Provenote`
}

export function olderDetail(n: number): string {
  const [them, their, each] = n === 1 ? ['it', 'its', 'It'] : ['them', 'their', 'Each one']
  return (
    `Chat works with ${them} as ${n === 1 ? 'it is' : 'they are'}. Reading ${them} again adds ${their} references, figures and ` +
    `tables. ${each} can take a few minutes, in the background: you can keep working, or stop it.`
  )
}

/** Whether the offer stands above the documents: *Not now* puts it away until the next version. */
export function offerShown(older: number, offer: string | null, notNow: string | null): boolean {
  return older > 0 && offer !== null && offer !== notNow
}
