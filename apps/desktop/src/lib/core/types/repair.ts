// TypeScript mirror of the repair payloads (apps/api/models/repair.py, ADR-062). A change there
// and here belong in the same commit (apps/desktop/CLAUDE.md).

/** What keeps a library closed. `null` on the wire: nothing, or a failure that could not be sorted. */
export type LibraryFault = 'missing' | 'in_use' | 'unreadable' | 'damaged' | 'index_damaged'

export type RepairAction = 'rebuild-index' | 'rebuild-library' | 'new-library' | 'reset-settings'

/** One repair, described before anything moves. */
export interface RepairPreview {
  action: RepairAction
  label: string
  /** What stays, and what the repaired library will not have. */
  keeps: string
  /** What happens after it. */
  then: string
  /** The parts that would move, by full path. */
  moves: string[]
  /** Where they would go. */
  target: string
}

/** What the repair this engine started with did. */
export interface RepairOutcome {
  action: RepairAction
  moves: { source: string; target: string }[]
  /** Why it moved nothing; null when it moved something. */
  refused: string | null
}

/** Something an earlier repair moved, still on the disk. */
export interface SetAside {
  path: string
  bytes: number
}

export interface RepairState {
  data_home: string
  fault: LibraryFault | null
  /** What the last asked-for check of an open library said; null before any. */
  checked: string | null
  repairs: RepairPreview[]
  /** *Reset settings*, whatever the library's state; null with none saved. */
  reset: RepairPreview | null
  outcome: RepairOutcome | null
  set_aside: SetAside[]
  /** Documents the library lists and search cannot reach; null when that is not known. */
  unindexed: number | null
  /** How many more have no file where the library says. */
  unindexed_gone: number
}
