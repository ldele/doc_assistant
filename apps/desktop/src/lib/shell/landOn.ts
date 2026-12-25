// Brings one row of a scrolling pane into view and lights it for a moment (`.set-found`), by the
// row's `data-set`. The Settings window uses it for a search result and for a door from elsewhere.
//
// The row may arrive later than the page, and what stands above it may grow once it has (*Manage
// files* scans the folder). So the pane goes to the row again as content comes in, until the reader
// scrolls, presses a key or clicks: their own move always wins.

/** How long late content is waited for. */
const PATIENCE_MS = 3000
/** Room left above the row, so its heading shows. */
const ABOVE_PX = 40
const OWN_MOVES = ['wheel', 'pointerdown', 'keydown', 'touchstart'] as const

/** Goes to the row now, and again while content arrives. Returns what stops it. */
export function landOn(pane: HTMLElement, anchor: string): () => void {
  let lit = false
  const go = (): void => {
    const row = pane.querySelector<HTMLElement>(`[data-set="${anchor}"]`)
    if (!row) return
    pane.scrollTop += row.getBoundingClientRect().top - pane.getBoundingClientRect().top - ABOVE_PX
    if (lit) return
    lit = true
    row.classList.add('set-found')
    row.addEventListener('animationend', () => row.classList.remove('set-found'), { once: true })
  }
  const grown = new MutationObserver(go)
  const stop = (): void => {
    clearTimeout(timer)
    grown.disconnect()
    for (const ev of OWN_MOVES) pane.removeEventListener(ev, stop)
  }
  const timer = setTimeout(stop, PATIENCE_MS)
  for (const ev of OWN_MOVES) pane.addEventListener(ev, stop, { passive: true })
  grown.observe(pane, { childList: true, subtree: true })
  go()
  return stop
}
