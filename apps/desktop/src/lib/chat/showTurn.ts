// Opening a chat at one of its turns, from a search: the turn comes to the top of the pane, or, when
// the words found are far down a long answer, those words come into view. The words are marked on
// the page itself (the CSS Custom Highlight API), so the answer's own markup is never touched; a
// webview without it still scrolls to them.
//
// Finding the words and choosing the place are pure, so `npm test` reaches them.

import type { FoundAt } from '../shell/search'

const HIGHLIGHT = 'found-words'

/** Where `words` stand in the text as shown, or null. The page puts a line break, or nothing at
 *  all, where the answer had a space or a list mark, so any space between them will do. */
export function findWords(text: string, words: string): { start: number; end: number } | null {
  const parts = words.split(/\s+/).filter(Boolean)
  if (parts.length === 0) return null
  const pattern = parts.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('\\s*')
  const m = new RegExp(pattern, 'iu').exec(text)
  return m ? { start: m.index, end: m.index + m[0].length } : null
}

/** Space kept above a turn, and the part of the pane its top may take before the words count more. */
const ABOVE = 8
const TOP_PART = 0.6

/** How far to scroll: the turn at the top when the words then show too, else the words a third of
 *  the way down. All three in pixels, the first two from the top of what scrolls. */
export function placeFor(turnTop: number, wordsTop: number | null, paneHeight: number): number {
  const atTurn = Math.max(0, turnTop - ABOVE)
  if (wordsTop === null || wordsTop - turnTop <= paneHeight * TOP_PART) return atTurn
  return Math.max(0, wordsTop - paneHeight / 3)
}

/** The words' place on the page, as a range over the text nodes that hold them. */
function rangeOf(root: Element, words: string): Range | null {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const nodes: { node: Node; start: number }[] = []
  let flat = ''
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    nodes.push({ node: n, start: flat.length })
    flat += n.textContent ?? ''
  }
  const found = findWords(flat, words)
  if (!found) return null
  const at = (offset: number) => nodes.findLast((x) => x.start <= offset) ?? nodes[0]
  const first = at(found.start)
  const last = at(found.end - 1)
  const range = document.createRange()
  range.setStart(first.node, found.start - first.start)
  range.setEnd(last.node, found.end - last.start)
  return range
}

/** Scroll the open chat to one of its turns and mark the words. False when it has no such turn. */
export function showTurn(pane: HTMLElement, at: FoundAt): boolean {
  const turn = pane.querySelector(`[data-record="${CSS.escape(at.recordId)}"]`)
  if (!turn) return false
  const part = turn.querySelector(at.where === 'question' ? '.you' : '.assistant')
  const range = part ? rangeOf(part, at.match) : null
  const top = pane.getBoundingClientRect().top - pane.scrollTop
  pane.scrollTop = placeFor(
    turn.getBoundingClientRect().top - top,
    range ? range.getBoundingClientRect().top - top : null,
    pane.clientHeight,
  )
  forgetWords()
  if (range && 'highlights' in CSS) CSS.highlights.set(HIGHLIGHT, new Highlight(range))
  return true
}

/** Take the mark off the words. */
export function forgetWords(): void {
  if (typeof CSS !== 'undefined' && 'highlights' in CSS) CSS.highlights.delete(HIGHLIGHT)
}
