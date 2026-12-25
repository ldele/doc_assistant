// `use:keepPlace={key}` on a scrolling list: it opens where the reader left it (places.ts).
//
// The key names the list on show. When it changes while the element stays (another folder), the new
// list opens at its own place, or at its top.
//
// A list whose content arrives later (the Library's Summary is counted by the engine) is too short
// to scroll at first. The place is then tried again as the content grows, until it is reached or
// the reader scrolls, presses a key or clicks: their own move always wins.

import { tick } from 'svelte'
import type { Action } from 'svelte/action'
import { placeOf, rememberPlace } from './places'

/** How long late content is waited for. */
const PATIENCE_MS = 3000
const OWN_MOVES = ['wheel', 'pointerdown', 'keydown', 'touchstart'] as const

export const keepPlace: Action<HTMLElement, string> = (node, first) => {
  let key = first
  let waiting = false
  let stopWaiting = (): void => {}

  function goTo(top: number): void {
    stopWaiting()
    node.scrollTop = top
    if (top - node.scrollTop < 1) return
    const grown = new MutationObserver(() => {
      node.scrollTop = top
      if (top - node.scrollTop < 1) stopWaiting()
    })
    const timer = setTimeout(() => stopWaiting(), PATIENCE_MS)
    const stop = (): void => {
      waiting = false
      stopWaiting = () => {}
      clearTimeout(timer)
      grown.disconnect()
      for (const ev of OWN_MOVES) node.removeEventListener(ev, stop)
    }
    stopWaiting = stop
    waiting = true
    for (const ev of OWN_MOVES) node.addEventListener(ev, stop, { passive: true })
    grown.observe(node, { childList: true, subtree: true })
  }

  // Not while waiting: where a short list stopped is not where the reader left it.
  const onScroll = (): void => {
    if (!waiting) rememberPlace(key, node.scrollTop)
  }
  node.addEventListener('scroll', onScroll, { passive: true })
  goTo(placeOf(key) ?? 0)

  return {
    update(next: string) {
      if (next === key) return
      key = next
      // After the new list is drawn: until then the old one's height would cut the place short.
      const top = placeOf(next) ?? 0
      void tick().then(() => {
        if (key === next) goTo(top)
      })
    },
    destroy() {
      stopWaiting()
      node.removeEventListener('scroll', onScroll)
    },
  }
}
