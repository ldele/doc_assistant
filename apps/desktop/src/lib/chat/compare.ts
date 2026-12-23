// What a retrieval comparison shows first: the passages the trial settings change, then the ones both
// sides found. Pure, so `node:test` runs it (compare.test.ts); the diff itself is the engine's.
import type { CompareResult, CompareRow, CompareSource } from '../core/types'

export interface CompareGroup {
  id: 'added' | 'left_out' | 'both'
  title: string
  rows: CompareRow[]
}

export function compareGroups(rows: CompareRow[]): CompareGroup[] {
  const pick = (status: CompareRow['status']) => rows.filter((r) => r.status === status)
  const groups: CompareGroup[] = [
    { id: 'added', title: 'Found only with your settings', rows: pick('only_in_b') },
    { id: 'left_out', title: 'Found only with the defaults', rows: pick('only_in_a') },
    { id: 'both', title: 'Found with both', rows: pick('in_both') },
  ]
  return groups.filter((g) => g.rows.length > 0)
}

/** The passage a row shows: your side's, else the defaults'. */
export function shownSource(row: CompareRow): CompareSource | null {
  return row.source_b ?? row.source_a
}

/** Where a passage both sides found moved, or '' when it kept its place. */
export function moved(row: CompareRow): string {
  if (!row.source_a || !row.source_b || row.source_a.rank === row.source_b.rank) return ''
  return `was ${row.source_a.rank}, now ${row.source_b.rank}`
}

/** Fewer passages than asked for is the search's answer, not a cut list. */
export function foundFewer(r: CompareResult): string {
  const found = r.sources_b.length
  if (found === 0 || found >= r.eff_b.top_k) return ''
  return `Your settings ask for ${r.eff_b.top_k} passages; the search found ${found} different ${found === 1 ? 'one' : 'ones'} for this question.`
}
