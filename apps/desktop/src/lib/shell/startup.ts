// Readiness-gate timing: how long to wait between `/api/health` polls, and what to tell the user
// while waiting. Pure and dependency-free so `node:test` can run it (the polling loop that USES it
// lives in App.svelte, which node cannot load).
//
// Why this exists (KI-39, 2026-08-06). The gate used to poll 60 times at 1 s and then set
// `status = 'down'` **permanently** — the `$effect` reads no reactive state before its `await`, so
// it runs once per mount with no retry and no control to trigger one. Against a PyInstaller
// **onefile** sidecar that extracts ~1.5 GB to %TEMP% before uvicorn binds. RG-012 measured health
// at ~30 s — half that budget — on an idle VM with an NVMe disk and the file cache warm from the
// install that had just written those bytes. On a slower machine, or with an antivirus scanning a
// 1.5 GB extraction, exceeding 60 s is plausible, and the result was not "slow" but terminal.
//
// So: **there is no terminal state here.** A backend that has not answered yet is not a backend
// that never will. We keep polling, and we change what we *say* as time passes.

import type { LibraryOpening } from '../core/types/health'

/** A first launch unpacking a large bundle is normal; say so rather than showing a silent dot. */
export const FIRST_LAUNCH_HINT_MS = 20_000

/** Past this, something is likely actually wrong — show it as a fault, but KEEP POLLING so the
 *  app self-heals the moment the backend arrives, with no relaunch. */
export const STALLED_MS = 90_000

/**
 * Delay before poll `attempt` (0-based).
 *
 * 1 s while a warm start is still plausible, easing to 5 s so a genuinely slow first launch is not
 * spinning a request every second for minutes. Bounded — never grows without limit, because the
 * whole point is that a late backend still gets noticed promptly.
 */
export function backoffDelayMs(attempt: number): number {
  if (attempt < 10) return 1_000
  if (attempt < 20) return 2_000
  return 5_000
}

/** While the engine answers and the library is still opening, the wait is known to be working, and
 *  its end is worth noticing at once. The request goes to this computer. */
export const OPENING_POLL_MS = 1_000

/** How far the opening library has got, or why it cannot open, in one line; `null` when the engine
 *  has not answered at all (`startupPhase` covers that) or the library is open. */
export function openingLine(opening: LibraryOpening | null): string | null {
  if (!opening) return null
  if (opening.status === 'repair') return opening.reason ?? 'This library could not be opened.'
  const what = opening.stage.charAt(0).toUpperCase() + opening.stage.slice(1)
  return `${what}… ${Math.round(opening.seconds)} s`
}

/** What a page that reads from the library says until it is open. `trouble`: why no engine
 *  answers, when that is known; the page is then waiting for nothing by itself. */
export function waitingLine(opening: LibraryOpening | null, trouble: string | null = null): string {
  if (trouble) return `${trouble}. This page fills in once an engine answers again.`
  if (!opening) return 'Waiting for the engine. This page fills in by itself once it has started.'
  if (opening.status === 'repair') return openingLine(opening) ?? ''
  return 'Your library is opening. This page fills in by itself once it is open.'
}

/** The note over what the window remembers from last time, shown until the library is open. */
export function snapshotLine(opening: LibraryOpening | null, trouble: string | null = null): string {
  const shown = 'Showing your library as it was last time'
  if (trouble) return `${shown}. ${trouble}, so nothing here can be changed.`
  return opening?.status === 'repair'
    ? `${shown}. It could not be opened this time, so nothing here can be changed.`
    : `${shown} while the engine starts. Changes work once it is ready.`
}

/** `lost`: the engine had answered and has stopped (a crash, a killed process). The window keeps
 *  asking, as at launch, and goes back to ready by itself if it returns. */
export type StartupPhase = 'connecting' | 'slow' | 'stalled' | 'lost'

/** While the engine is ready and the window is in view, how often to ask whether it still answers.
 *  Without it, an engine that stopped was noticed only by the next question failing. The request
 *  goes to this computer and reads a count. */
export const HEARTBEAT_MS = 15_000

/** What to tell the user, given how long the backend has been silent. */
export function startupPhase(elapsedMs: number): StartupPhase {
  if (elapsedMs >= STALLED_MS) return 'stalled'
  if (elapsedMs >= FIRST_LAUNCH_HINT_MS) return 'slow'
  return 'connecting'
}

/** The same, for an engine that is silent: one that had answered before is `lost`, not starting. */
export function silentPhase(elapsedMs: number, hadAnswered: boolean): StartupPhase {
  return hadAnswered ? 'lost' : startupPhase(elapsedMs)
}
