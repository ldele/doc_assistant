// The zoom on screen (Ctrl and +, - or 0 in the installed app), kept between launches. The window
// does the zooming (lib/core/tauri.ts); in a browser its own zoom does, and this stays at 100.
import { setWindowZoom } from '../core/tauri'
import { storedZoom, zoomAfter, type ZoomAction } from './zoom'

const STORAGE_KEY = 'zoom'

export const zoom = $state({ percent: 100 })

// The level last asked for: a second press must not wait for the first one's answer.
let asked = 100

async function goTo(percent: number): Promise<void> {
  asked = percent
  const done = await setWindowZoom(percent / 100)
  if (asked !== percent) return
  // Refused: the number shown stays the true one.
  if (!done) asked = zoom.percent
  else zoom.percent = percent
}

/** Put back the level the last launch ended with. */
export function restoreZoom(): void {
  let stored: string | null = null
  try {
    stored = localStorage.getItem(STORAGE_KEY)
  } catch {
    // No storage: 100 %.
  }
  const percent = storedZoom(stored)
  if (percent !== 100) void goTo(percent)
}

export function changeZoom(action: ZoomAction): void {
  void goTo(zoomAfter(asked, action)).then(() => {
    try {
      localStorage.setItem(STORAGE_KEY, String(zoom.percent))
    } catch {
      // No storage: the level holds until the window closes.
    }
  })
}
