// What the window says when no engine answers (ADR-062, choices 1, 5 and 6), and whether the
// engine that does answer is this window's own. Pure, so `node:test` reaches it; the shell's side
// is `src-tauri/src/engine.rs`, the calls are in `lib/core/tauri.ts`.

import type { EngineState } from '../core/tauri'
import type { Health, LibraryOpening } from '../core/types/health'
import type { StartupPhase } from './startup'

/** What a person can press on the *No engine* window, in the order it is drawn. */
export type EngineAction = 'end-holder' | 'retry' | 'look-again' | 'choose-library' | 'own-library'

export interface EngineTrouble {
  title: string
  /** What happened, and what to do about it when that is not a button. */
  sentence: string
  actions: EngineAction[]
}

/** Whether an answer on the engine's port comes from the engine this shell started. In a browser
 *  and in development there is no such engine, and whatever answers is the one meant. */
export function isOwnEngine(h: Health | LibraryOpening, engine: EngineState | null): boolean {
  if (engine === null || engine.state === 'development') return true
  return h.this_launch === true
}

/** The trouble to show, or null while there is none: the engine runs, is starting, or answers. */
export function engineTrouble(engine: EngineState | null, phase: StartupPhase): EngineTrouble | null {
  if (engine === null || engine.state === 'development') return null
  const libraries: EngineAction[] =
    engine.library === null ? ['choose-library'] : ['choose-library', 'own-library']
  switch (engine.state) {
    case 'not_in_install':
      return {
        title: 'Part of the app is missing',
        sentence:
          'The engine that reads your library is not in this installation. Install Provenote again; your library stays where it is.',
        actions: ['retry'],
      }
    case 'port_taken': {
      const h = engine.holder
      if (h?.ours)
        return {
          title: 'Another Provenote engine is still running',
          sentence: `The engine could not start: ${h.name} (process ${h.pid}), left by an earlier Provenote, is using port ${engine.port}.`,
          actions: ['end-holder', 'retry'],
        }
      if (h?.other_window)
        return {
          title: 'Provenote is already open',
          sentence: `Another window of Provenote is open, and its engine is using port ${engine.port}. Use that window, or close it and try again.`,
          actions: ['retry'],
        }
      const who = h ? `${h.name} (process ${h.pid})` : 'another program'
      return {
        title: 'Another program is in the way',
        sentence: `The engine could not start: ${who} is using port ${engine.port}. Close it, then try again.`,
        actions: ['retry'],
      }
    }
    case 'library_missing':
      return {
        title: 'Your library was not found',
        sentence: `The library at ${engine.library ?? ''} was not found. If it is on a drive that is not connected, connect it and look again. Nothing was created or changed.`,
        actions: ['look-again', ...libraries],
      }
    case 'stopped':
      return {
        title: 'The engine stopped',
        sentence: `The part of the app that reads your library ended by itself${engine.detail ? ` (${engine.detail})` : ''}. Its last lines are below.`,
        actions: ['retry', ...libraries],
      }
    case 'running':
      return phase === 'stalled'
        ? {
            title: 'The engine has not answered yet',
            sentence:
              'It has been silent for a minute and a half. A first launch on a slow disk can take longer, and the window carries on by itself when it answers.',
            actions: ['retry', ...libraries],
          }
        : null
  }
}

export const ACTION_LABELS: Record<EngineAction, { label: string; hint: string }> = {
  'end-holder': { label: 'End it and try again', hint: 'Ends that engine, then starts this one' },
  retry: { label: 'Try again', hint: 'Start the engine again' },
  'look-again': { label: 'Look again', hint: 'Look for the library folder again, for a drive that was not connected' },
  'choose-library': { label: 'Choose another library…', hint: 'Open a library kept in another folder' },
  'own-library': { label: "Use the app's own library", hint: 'Open the library this app keeps for itself' },
}

/** What *Copy details* puts on the clipboard, for a message to whoever helps. */
export function troubleDetails(engine: EngineState, sentence: string, version: string | null): string {
  return [
    `Provenote ${version ?? '(version unknown)'}`,
    sentence,
    `Library: ${engine.library ?? "the app's own"}`,
    '',
    ...engine.log,
  ].join('\n')
}
