// The part of the search window that the engine answers: asked once typing rests, and only the
// last request counts. A letter typed meanwhile drops the request before it, so an old answer
// never lands under new words.
//
// Same shape as lib/chat/opener.ts, with a wait before asking. Pure, so `npm test` reaches it.

/** How long typing rests before the engine is asked. */
export const REST_MS = 200

export type Asked<T> =
  | { state: 'idle' }
  | { state: 'looking' }
  | { state: 'failed' }
  | { state: 'found'; found: T }

export interface Asker {
  /** Ask about `text` once typing rests; `now` asks at once (*Try again*). */
  ask: (text: string, now?: boolean) => void
  /** Drop what is asked and forget what was found. */
  drop: () => void
}

export function createAsker<T>(
  load: (text: string, signal: AbortSignal) => Promise<T>,
  set: (asked: Asked<T>) => void,
): Asker {
  let timer: ReturnType<typeof setTimeout> | undefined
  let running: AbortController | null = null

  function stop(): void {
    clearTimeout(timer)
    running?.abort()
    running = null
  }

  async function run(text: string): Promise<void> {
    const mine = new AbortController()
    running = mine
    try {
      const found = await load(text, mine.signal)
      if (!mine.signal.aborted) set({ state: 'found', found })
    } catch (e) {
      if (mine.signal.aborted) return
      console.error('search failed', e)
      set({ state: 'failed' })
    }
  }

  return {
    ask(text, now = false) {
      stop()
      set({ state: 'looking' })
      if (now) void run(text)
      else timer = setTimeout(() => void run(text), REST_MS)
    },
    drop() {
      stop()
      set({ state: 'idle' })
    },
  }
}
