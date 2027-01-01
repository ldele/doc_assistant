// *Re-run ingestion* dialog state (ADR-048, ROADMAP 20/21; ADR-064 choice 5): which documents it
// re-runs, the label it names them by, and the parts ticked when it opens. And the *Re-run report*
// (ROADMAP 121): the dialog closes on *Re-run*, and what each part did is opened afterwards, from
// the document page or from the re-run's row on the indexing screen.
//
// A `.svelte.ts` rune module beside the pure, tested `reingest.ts` (the label, the cost statement,
// the report). One dialog, four doors, each calling `openRerun` directly: *Re-run…* beside the
// document page's title and beside a warning there, *Re-run text now…* in its letter-spacing block,
// *Re-run…* on the Library's select bar and *Re-run text now…* in Settings › Documents. App mounts
// the dialog while `rerun.targets` is set, because it mounts every overlay.
//
// What a finished re-run changed is read again by App's own watch on the indexing run, and by the
// open document page as soon as its own document is done.

import type { ReingestOutcome } from '../core/types'

export const rerun = $state({
  /** The documents to re-run; `null` while the dialog is closed. */
  targets: null as string[] | null,
  /** What is being re-run, in the user's terms: a title, or "12 documents". */
  label: '',
  /** Parts ticked on open, when the door knows which one applies (the letter-spacing doors take
   *  effect through Text & chunks). Still the user's to start. */
  parts: [] as string[],
})

export function openRerun(ids: string[], label: string, parts: string[] = []): void {
  if (ids.length === 0) return
  rerun.targets = ids
  rerun.label = label
  rerun.parts = parts
}

export function closeRerun(): void {
  rerun.targets = null
}

export interface RerunReportView {
  /** The document, by its title or file name. */
  name: string
  /** When the re-run ended, as a date the page formats; null when it is not known. */
  finishedAt: string | null
  outcomes: ReingestOutcome[]
}

export const rerunReport = $state({
  /** The report on screen; null while the dialog is closed. */
  open: null as RerunReportView | null,
})

export function openRerunReport(view: RerunReportView): void {
  rerunReport.open = view
}

export function closeRerunReport(): void {
  rerunReport.open = null
}
