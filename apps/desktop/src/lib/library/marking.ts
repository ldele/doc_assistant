// Marking a paper's reference list (ADR-077, docs/wireframes/mark-the-reference-list.md): what the
// screens say, and which entries they show. Pure, tested under node:test; the state is
// `marking.svelte.ts`.
import type { MarkedPlace, TriedEntry, TriedList } from '../core/types/referenceList.ts'

/** Most rows shown before *Show all*. Structural: the card stays shorter than a window. */
const PREVIEW_ROWS = 8

const n = (v: number): string => v.toLocaleString('en-US')
const entries = (v: number): string => `${n(v)} ${v === 1 ? 'entry' : 'entries'}`

/** "76 entries, 1 to 76" */
export function listTitle(t: TriedList): string {
  const first = t.entries[0]?.number
  const last = t.entries.at(-1)?.number
  const range = t.numbered && first && last && t.entries.length > 1 ? `, ${first} to ${last}` : ''
  return `${entries(t.entries.length)}${range}`
}

/** How the list differs from the one the app has, in one line. */
export function listAgainstNow(t: TriedList): string {
  if (t.now === 0) return 'The app has none now.'
  const added = t.entries.filter((e) => e.change === 'new').length
  const moved = t.entries.filter((e) => e.change === 'renumbered').length
  const parts: string[] = []
  if (added > 0) parts.push(`${n(added)} ${added === 1 ? 'is' : 'are'} new`)
  if (moved > 0) parts.push(`${n(moved)} ${moved === 1 ? 'gets its right number' : 'get their right numbers'}`)
  const now = `The app has ${n(t.now)} now.`
  if (parts.length === 0) return t.gone === 0 ? `${now} This list is the same.` : now
  return `${now} ${parts.join(', and ')}.`
}

/** What to look at before keeping the list; empty when nothing stands out. */
export function listDoubts(t: TriedList): string[] {
  const out: string[] = []
  if (t.gone > 0) {
    out.push(
      `${entries(t.gone)} of the app's list ${t.gone === 1 ? 'is' : 'are'} not in this one, and would go.`,
    )
  }
  if (t.skipped.length > 0) {
    const shown = t.skipped.slice(0, 5).join(', ')
    const more = t.skipped.length > 5 ? ` and ${n(t.skipped.length - 5)} more` : ''
    out.push(`${t.skipped.length === 1 ? 'Number' : 'Numbers'} ${shown}${more} ${t.skipped.length === 1 ? 'is' : 'are'} not in it.`)
  }
  return out
}

/** Which rows to show first: the first entry, the last, and what changes with a row on each side. */
export function previewRows(list: TriedEntry[]): number[] {
  if (list.length <= PREVIEW_ROWS) return list.map((_, i) => i)
  const keep = new Set([0, list.length - 1])
  const near = list.flatMap((e, i) => (e.change === null ? [] : [i, i - 1, i + 1]))
  for (const i of [...near, 1, 2, list.length - 2]) {
    if (keep.size >= PREVIEW_ROWS) break
    if (i >= 0 && i < list.length) keep.add(i)
  }
  return [...keep].sort((a, b) => a - b)
}

/** "pages 12 to 14" */
export function pagesOf(p: Pick<MarkedPlace, 'first_page' | 'last_page'>): string {
  return p.first_page === p.last_page ? `page ${p.first_page}` : `pages ${p.first_page} to ${p.last_page}`
}

/** The line under *References* that says whose list it is; `day` is when it was marked. */
export function placeLine(p: MarkedPlace, day: string): string {
  return `From the place you marked, ${pagesOf(p)}, ${day}`
}

/** The page number typed in *Source*, or null when it is not one. */
export function typedPage(text: string): number | null {
  const t = text.trim()
  return /^\d{1,6}$/.test(t) ? Number(t) : null
}
