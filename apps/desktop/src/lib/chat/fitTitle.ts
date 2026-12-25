// A one-line title that ends on a whole word (walk of 2026-12-23). The browser's own clamp breaks at
// a word and then takes letters from it when the "…" does not fit, so the cut is measured here.
import type { Action } from 'svelte/action'

/** The most whole words of `text` that fit `width` with "…" after them; `text` itself when it fits.
 *  When not even the first word fits, `text` too: the style's own ellipsis then cuts inside it. */
export function cutAtWord(text: string, width: number, measure: (s: string) => number): string {
  if (measure(text) <= width) return text
  const words = text.trim().split(/\s+/)
  let lo = 0
  let hi = words.length - 1
  const cut = (n: number): string => `${words.slice(0, n).join(' ').replace(/[,;:.\-–—]+$/, '')}…`
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2)
    if (measure(cut(mid)) <= width) lo = mid
    else hi = mid - 1
  }
  return lo === 0 ? text : cut(lo)
}

let pen: CanvasRenderingContext2D | null = null
const fits = new WeakMap<Element, () => void>()
let sizes: ResizeObserver | null = null

/** Writes the title into its element, cut to the row, again whenever the row's width changes.
 *  `data-cut` marks one that was cut: its row's hover text says it whole. */
export const fitTitle: Action<HTMLElement, string> = (node, title) => {
  let text = title
  const fit = (): void => {
    pen ??= document.createElement('canvas').getContext('2d')
    const width = node.clientWidth
    let shown = text
    if (pen && width > 0) {
      const p = pen
      p.font = getComputedStyle(node).font
      shown = cutAtWord(text, width, (s) => p.measureText(s).width)
    }
    if (node.textContent !== shown) node.textContent = shown
    node.toggleAttribute('data-cut', shown !== text || node.scrollWidth > node.clientWidth)
  }
  sizes ??= new ResizeObserver((entries) => {
    for (const e of entries) fits.get(e.target)?.()
  })
  fits.set(node, fit)
  fit()
  sizes.observe(node)
  void document.fonts?.ready.then(fit) // measured in the fallback font until the app's own is in
  return {
    update(next) {
      text = next
      fit()
    },
    destroy() {
      sizes?.unobserve(node)
      fits.delete(node)
    },
  }
}
