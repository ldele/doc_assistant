// The installed app's zoom, in percent: its steps, and what a stored value may be. Pure, so
// `zoom.test.ts` pins it; `zoom.svelte.ts` holds the level on screen and asks the window for it.

/** A browser's own steps, from half to double size. */
export const ZOOM_STEPS = [50, 67, 75, 80, 90, 100, 110, 125, 150, 175, 200] as const

export type ZoomAction = 'zoom-in' | 'zoom-out' | 'zoom-reset'

/** The level one press leads to. At either end it stays where it is. */
export function zoomAfter(percent: number, action: ZoomAction): number {
  if (action === 'zoom-reset') return 100
  if (action === 'zoom-in') return ZOOM_STEPS.find((s) => s > percent) ?? ZOOM_STEPS[ZOOM_STEPS.length - 1]
  return [...ZOOM_STEPS].reverse().find((s) => s < percent) ?? ZOOM_STEPS[0]
}

/** The level a stored value stands for: one of the steps, or 100 for anything else. */
export function storedZoom(stored: string | null): number {
  const n = Number(stored)
  return (ZOOM_STEPS as readonly number[]).includes(n) ? n : 100
}
