// Opening a past chat: what the screen knows while the engine reads it.
//
// The chat is marked at once, a line says it is opening once that takes long enough to notice, and
// a failure says so instead of only reaching the developer console. When the reader presses
// another chat before the first one arrives, the last press wins: the late answer is dropped.

/** How long an opening may take before a line about it appears (a shorter one would only flash). */
export const NOTICE_MS = 150

export interface Opening {
  id: string
  /** It is taking long enough to say so. */
  slow: boolean
  failed: boolean
}

export interface Opener<T> {
  /** Read one chat; resolves to it, or to `null` when it failed or another press replaced it. */
  open: (id: string) => Promise<T | null>
  /** Forget the chat being opened, or the failure shown. */
  cancel: () => void
}

/** `set` is told of every change: the chat being opened, then `null` once it is on screen. */
export function createOpener<T>(
  load: (id: string) => Promise<T>,
  set: (opening: Opening | null) => void,
): Opener<T> {
  let press = 0
  let timer: ReturnType<typeof setTimeout> | undefined

  function cancel(): void {
    press++
    clearTimeout(timer)
    set(null)
  }

  async function open(id: string): Promise<T | null> {
    cancel()
    const mine = press
    set({ id, slow: false, failed: false })
    timer = setTimeout(() => set({ id, slow: true, failed: false }), NOTICE_MS)
    try {
      const got = await load(id)
      if (mine !== press) return null
      cancel()
      return got
    } catch (e) {
      if (mine !== press) return null
      console.error('open conversation failed', e)
      clearTimeout(timer)
      set({ id, slow: false, failed: true })
      return null
    }
  }

  return { open, cancel }
}
