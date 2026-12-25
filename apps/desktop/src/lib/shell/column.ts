// The page's centred column. `App.svelte` gives <main> the whole width and turns what is left on each
// side into padding, so the scrolling areas inside can reach across it.

/** The chat's reading measure, about 68 characters a line (px). */
export const CHAT_COLUMN = 820
/** The Library is an inventory grid and the Graph a drawing: both use the width, up to here (px). */
export const WIDE_COLUMN = 1500

/** What is left on each side of a column of at most `cap` px, centred in `width`. */
export function sideGap(width: number, cap: number): number {
  return Math.max(0, (width - cap) / 2)
}
