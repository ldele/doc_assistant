// The words around a repair (ADR-062, choice 3). What moves and where comes from the engine
// (`library_repair.preview`); this puts it into the sentences a person reads before and after.

import type { RepairAction, RepairOutcome, RepairPreview, RepairState } from '../core/types/repair'

/** The last part of a path, whichever way its slashes lean. */
export function fileName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path
}

/** A part of a library as a person knows it; a file they may look for keeps its own name. */
function partName(path: string): string {
  const name = fileName(path)
  if (name.startsWith('chroma') || name.startsWith('sparse_index')) return 'the search index'
  if (name === 'skeleton') return 'the concept map'
  return name.startsWith('library.db') ? 'library.db' : name
}

/** Before anything moves: what moves, where to, what stays, what comes next. */
export function repairQuestion(p: RepairPreview): string[] {
  const parts = p.action === 'new-library' ? [p.moves[p.moves.length - 1]] : [...new Set(p.moves.map(partName))]
  const what = new Intl.ListFormat('en-US').format(parts)
  const line = `${what} ${parts.length === 1 ? 'moves' : 'move'} to ${p.target}. Nothing is deleted.`
  return [line.charAt(0).toUpperCase() + line.slice(1), p.keeps, p.then]
}

/** The confirm button: what it does, never *OK*. */
export const REPAIR_VERBS: Record<RepairAction, string> = {
  'rebuild-index': 'Rebuild',
  'rebuild-library': 'Rebuild',
  'new-library': 'Start a new library',
  'reset-settings': 'Reset',
}

const DONE: Record<RepairAction, string> = {
  'rebuild-index': 'The search index was set aside and is being rebuilt',
  'rebuild-library': 'The damaged library was set aside and a new one was made',
  'new-library': 'The old library was set aside and an empty one was started',
  'reset-settings': 'The settings were set aside and the app is back to its defaults',
}

/** What the repair this engine started with did, or why it did nothing. */
export function outcomeLine(o: RepairOutcome): string {
  return o.refused ?? `${DONE[o.action]}.`
}

/** The documents search cannot reach, or null when there are none to speak of. */
export function unindexedLine(s: RepairState): string | null {
  if (s.unindexed === null || s.unindexed + s.unindexed_gone === 0) return null
  const docs = (n: number): string => `${n.toLocaleString('en-US')} document${n === 1 ? '' : 's'}`
  const gone =
    s.unindexed_gone === 0
      ? ''
      : ` ${docs(s.unindexed_gone)} cannot be read again: the file is no longer where the library says.`
  return s.unindexed === 0 ? gone.trim() : `Search cannot find ${docs(s.unindexed)} of this library yet.${gone}`
}

/** The Settings page a repair leads to once the library is open again: the rebuilt library is
 *  empty until its documents folder is read. */
export function afterRepair(o: RepairOutcome | null): 'documents' | 'storage' {
  return o !== null && o.refused === null && o.action === 'rebuild-library' ? 'documents' : 'storage'
}
