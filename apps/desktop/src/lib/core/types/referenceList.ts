// Marking a paper's reference list on its pages (ADR-077). Mirrors apps/api/models/reference_list.py
// — the wire contract: a change to the model and a change here belong in the same commit.
//
// Positions are shares of the page's width and height, 0 to 1, so they fit its picture at any size.

export type Box = [number, number, number, number]

export interface PagePress {
  page: number
  x: number
  y: number
}

/** An entry that can be pressed on a page: where it is, and what it opens with. */
export interface EntrySpot {
  press: PagePress
  boxes: Box[]
  text: string
}

export interface PageEntries {
  page: number
  page_count: number
  columns: number
  /** False for a picture of a page: there is nothing to press. */
  has_words: boolean
  spots: EntrySpot[]
}

export interface TriedEntry {
  number: string | null
  text: string
  /** Against the list the app has: not in it, or in it under another number. */
  change: 'new' | 'renumbered' | null
}

/** What a place gives, before it is kept. */
export interface TriedList {
  first: PagePress
  last: PagePress
  first_words: string
  last_words: string
  columns: number
  numbered: boolean
  entries: TriedEntry[]
  /** Numbers the list jumps over. */
  skipped: number[]
  /** How many entries the app has, and how many of those this reading does not hold. */
  now: number
  gone: number
  areas: { page: number; box: Box }[]
}

/** The mark a list came from. `lost`: its entries are not at their place any more, so the list
 *  shown is the app's own. */
export interface MarkedPlace {
  first_page: number
  last_page: number
  marked_at: string
  lost: boolean
}
