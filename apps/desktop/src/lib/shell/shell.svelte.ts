// App-shell state — the chrome that belongs to no single domain.
//
// A `.svelte.ts` rune module, and deliberately a **leaf**: it imports nothing from any sibling
// state module. That is what makes it safe for the pane components (step 5 phase 2) to import
// directly instead of receiving twenty-odd props each, and it is why the cross-domain readers can
// stay in App.svelte without an import cycle.
//
// What stays in App.svelte and must NOT move here:
//   · the nav-history `$effect` — it reads `shell.mode` *and* library collection/docId *and*
//     graph selection, so it is genuinely three domains wide;
//   · the readiness gate — it writes `health`/`status` here but also kicks conversations + folders;
//   · `selectMode` — it lazy-loads documents / families / folders / the graph, i.e. four domains;
//   · the chat-scope guard — reads folders, writes chat state.
// Those are orchestration. Moving them would trade coupling you can see for coupling you cannot.

import type { EngineState } from '../core/tauri'
import type { Health, LibraryOpening, SetupState } from '../core/types'
import type { SettingsSectionId } from '../settings/sections'
import { engineTrouble, type EngineTrouble } from './engine'
import type { LastAnswer } from './modelstate'
import { waitingLine, type StartupPhase } from './startup'

export type Mode = 'chat' | 'library' | 'graph'
export type ConnectionStatus = 'connecting' | 'ready' | 'down'

export const shell = $state({
  /** Which workspace the toolbar tabs select. Swapping it leaves chat state untouched. */
  mode: 'chat' as Mode,

  /** Mobile off-canvas drawer. Half the app closes it on selection, hence shell-owned and not a
   *  `prefs` value — it is transient navigation state, never persisted. */
  sidebarOpen: false,

  // Toolbar "more" surface + the two info modals it opens.
  appMenuOpen: false,
  showShortcuts: false,
  showAbout: false,

  /** The Settings window. Reachable from the app menu, its own gear and Ctrl/Cmd+,. */
  showSettings: false,
  /** Settings opens with the Re-index question asked: a rebuilt library is empty until then. */
  reindexAsked: false,
  /** Which Settings page to open on, when something opens Settings for a reason (the
   *  letter-spacing block's "All entries in Settings"). Read once by Settings, then cleared. */
  settingsSection: null as SettingsSectionId | null,
  /** The row of that page to land on (its `data-set`), or null for the page's top. */
  settingsAnchor: null as string | null,

  // Global-search overlay (Cmd/Ctrl-K). App owns the query and derives the results via the pure,
  // tested `search.ts`; GlobalSearch just renders.
  searchOpen: false,
  searchQuery: '',

  /** Backend health, polled by the readiness gate in App.svelte. `null` until the first
   *  successful poll — the status bar renders "starting the engine…" until then. */
  health: null as Health | null,
  status: 'connecting' as ConnectionStatus,

  /** The engine answers and its library is not open (ADR-062 choice 8): how far it has got, or why
   *  it cannot. `null` while nothing answers and once the library is open. Provider setup and the
   *  update check work while this is set; everything else waits for `status` to be `'ready'`. */
  opening: null as LibraryOpening | null,

  /** What the shell knows of the engine it started; null in a browser (ADR-062). */
  engine: null as EngineState | null,
  /** The trouble whose window was closed, by its title: the status bar opens it again. */
  troubleClosed: null as string | null,

  /** How long the backend has been silent, in words (KI-39). `'down'` above is now a *display*
   *  state, never a terminal one: the gate keeps polling through `'stalled'`, so a backend that
   *  arrives late still lands the app in `'ready'` without a relaunch. Timing + thresholds live in
   *  the pure, tested `startup.ts`. */
  startupPhase: 'connecting' as StartupPhase,

  /** First-run readiness (ADR-034), pulled once the backend answers and re-pulled after a
   *  provider/corpus change. `null` while unknown — the chat pane shows no setup banner until
   *  the answer is in, because guessing would flash "not set up" at a set-up install. */
  setup: null as SetupState | null,

  /** How the last question to a model ended: the status bar's evidence for a cloud model. */
  lastAnswer: null as LastAnswer | null,
})

/** Why no engine answers and what can be done, or null while there is nothing to say. */
export function currentTrouble(): EngineTrouble | null {
  if (shell.status === 'ready' || shell.opening !== null) return null
  return engineTrouble(shell.engine, shell.startupPhase)
}

/** What a page that reads from the library says until it is open. */
export function libraryWait(): string {
  return waitingLine(shell.opening, currentTrouble()?.title ?? null)
}

/** Whether the engine answers at all, its library open or not: what provider setup needs. */
export function engineAnswers(): boolean {
  return shell.status === 'ready' || shell.opening !== null
}
