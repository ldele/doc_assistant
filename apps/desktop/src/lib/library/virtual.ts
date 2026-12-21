// Which part of a long list to draw (the interface review, item 7).
//
// The Library drew every tile: at 2,000 documents each opening of the list froze the window for
// about 360 ms, at 10,000 for 2 s. Tiles and rows are of one height (DocumentGrid reserves each
// line), so the items on screen follow from the scroll position alone: draw those, a screen above
// and below, and pad the rest. Pure, so it is tested here; the component measures and scrolls.

/** The items to draw, `start` up to (not including) `end`, and the space that stands for the rest. */
export interface ListWindow {
  start: number
  end: number
  padTop: number
  padBottom: number
}

/** Items drawn before a row has been measured: enough to fill a tall window of small tiles. */
export const FIRST_DRAW = 60

/**
 * The window for a list of `count` items laid out `columns` to a row, one row every `pitch`
 * pixels (its height and the gap below it), seen from `viewTop` for `viewHeight` pixels, both in
 * the list's own coordinates. `overscan` pixels are drawn on each side, so a fast scroll or a Tab
 * to the next tile finds it drawn. With no pitch yet, the first `FIRST_DRAW` items and no padding.
 */
export function listWindow(
  count: number,
  columns: number,
  pitch: number | null,
  viewTop: number,
  viewHeight: number,
  overscan: number,
): ListWindow {
  if (count <= 0) return { start: 0, end: 0, padTop: 0, padBottom: 0 }
  if (pitch === null || pitch <= 0) return { start: 0, end: Math.min(count, FIRST_DRAW), padTop: 0, padBottom: 0 }
  const cols = Math.max(1, Math.floor(columns))
  const rows = Math.ceil(count / cols)
  const firstRow = clamp(Math.floor((viewTop - overscan) / pitch), 0, rows - 1)
  const lastRow = clamp(Math.ceil((viewTop + viewHeight + overscan) / pitch), firstRow + 1, rows)
  return {
    start: firstRow * cols,
    end: Math.min(count, lastRow * cols),
    padTop: firstRow * pitch,
    padBottom: (rows - lastRow) * pitch,
  }
}

/**
 * Where to scroll so item `index` is in view, or `null` when it already is: the list's
 * coordinates, nearest edge first, as `scrollIntoView({ block: 'nearest' })` would.
 */
export function scrollToShow(
  index: number,
  columns: number,
  pitch: number,
  viewTop: number,
  viewHeight: number,
): number | null {
  const top = Math.floor(index / Math.max(1, Math.floor(columns))) * pitch
  if (top < viewTop) return top
  if (top + pitch > viewTop + viewHeight) return top + pitch - viewHeight
  return null
}

function clamp(n: number, lo: number, hi: number): number {
  return Math.min(Math.max(n, lo), hi)
}

/**
 * Where an arrow key moves the focus in a list of `count` items laid out `cols` to a row
 * (interface review item 10): Left/Right one item, Up/Down one row, Home/End the ends. Null when
 * the key is not one of these, or the move would leave the list, so the press is not taken. A
 * single column (the list view) answers only Up, Down, Home and End.
 */
export function gridStep(index: number, count: number, cols: number, key: string): number | null {
  if (count <= 0 || index < 0 || index >= count) return null
  const c = Math.max(1, cols)
  let to: number
  if (key === 'ArrowRight' && c > 1) to = index + 1
  else if (key === 'ArrowLeft' && c > 1) to = index - 1
  else if (key === 'ArrowDown') to = index + c
  else if (key === 'ArrowUp') to = index - c
  else if (key === 'Home') to = 0
  else if (key === 'End') to = count - 1
  else return null
  if (to < 0 || to >= count || to === index) return null
  return to
}
