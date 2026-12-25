// The Tauri boundary (AD1/W0). The ONLY module allowed to touch `window.__TAURI__`.
//
// Why a global and not an npm package: `withGlobalTauri: true` in `tauri.conf.json` injects Tauri's
// own JS bundle at `window.__TAURI__`, and the dialog plugin injects itself into the same object.
// That keeps the frontend a deliberate 1-dep artifact (`marked`). Evidence and the two runtime
// assertions live in `docs/specs/feature-add-documents.md` W0.
//
// **`window.__TAURI__` exists only inside the Tauri window.** The dev/test loop for this app runs
// in a plain browser (Vite on 1420/5731), where it is `undefined`. Every export here is therefore
// written to *degrade*, never to throw: `isTauri()` is false, subscribing is a no-op returning a
// no-op unsubscribe, and the picker resolves to `null`. Callers branch on `isTauri()` to explain
// themselves in the UI; they never need a try/catch.

import type { RepairAction } from './types/repair'
import type { UpdateStatus } from './types/updates'

/** Payload of `tauri://drag-drop`, per `tauri/src/manager/window.rs` (`paths` + `position`). */
interface DragDropPayload {
  paths?: string[]
  position?: { x: number; y: number }
}

interface TauriEventApi {
  listen: <T>(event: string, handler: (e: { payload: T }) => void) => Promise<() => void>
}

interface TauriDialogApi {
  open: (opts: {
    multiple?: boolean
    directory?: boolean
    title?: string
    defaultPath?: string
  }) => Promise<string | string[] | null>
}

interface TauriCoreApi {
  invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>
}

/** The slice of Tauri's `Window` class the app's own title bar uses (ADR-065). Methods, so they
 *  are always called on the window object, never detached. */
interface TauriWindowHandle {
  minimize: () => Promise<void>
  toggleMaximize: () => Promise<void>
  close: () => Promise<void>
  isMaximized: () => Promise<boolean>
  isDecorated: () => Promise<boolean>
  onResized: (handler: () => void) => Promise<() => void>
  onFocusChanged: (handler: (e: { payload: boolean }) => void) => Promise<() => void>
}

interface TauriWindowApi {
  getCurrentWindow: () => TauriWindowHandle
}

interface TauriWebviewApi {
  getCurrentWebview: () => { setZoom: (factor: number) => Promise<void> }
}

interface TauriAppApi {
  getVersion: () => Promise<string>
}

interface TauriGlobal {
  app?: TauriAppApi
  core?: TauriCoreApi
  event?: TauriEventApi
  dialog?: TauriDialogApi
  window?: TauriWindowApi
  webview?: TauriWebviewApi
}

function api(): TauriGlobal | null {
  const g = (globalThis as { __TAURI__?: TauriGlobal }).__TAURI__
  return g ?? null
}

/** True only inside the Tauri window. Drives what the UI offers rather than what it risks. */
export function isTauri(): boolean {
  return api() !== null
}

/** True when the picker is actually reachable — the plugin is registered *and* permitted. */
export function canPickFiles(): boolean {
  return typeof api()?.dialog?.open === 'function'
}

/** True when drag-drop can be subscribed to. Separate from `canPickFiles`: one can exist without
 *  the other (the event ships with core, the dialog is a plugin that must be registered). */
export function canReceiveDrops(): boolean {
  return typeof api()?.event?.listen === 'function'
}

/**
 * Subscribe to files dropped on the window. Returns an unsubscribe function — **always**, so the
 * caller's cleanup is unconditional even in a browser where nothing was subscribed.
 *
 * Tauri intercepts the OS drag before the DOM sees it (`dragDropEnabled` defaults true, and its
 * own docs say disabling it is *required* for HTML5 drag-and-drop on Windows), so this event is
 * the only route to real paths. HTML5 `drop` handlers would give `File` objects with no path.
 */
export function onFilesDropped(handler: (paths: string[]) => void): () => void {
  const listen = api()?.event?.listen
  if (!listen) return () => {}

  let stop: (() => void) | null = null
  let cancelled = false

  void listen<DragDropPayload>('tauri://drag-drop', (e) => {
    const paths = e.payload?.paths
    // A drag that carries no paths (text, a URL, an image from a browser) fires the same event.
    // Ignoring it is the honest read: nothing addable arrived.
    if (paths && paths.length > 0) handler(paths)
  }).then(
    (unlisten) => {
      if (cancelled) unlisten()
      else stop = unlisten
    },
    () => {
      /* subscription refused (capability missing) — the UI already degrades via canReceiveDrops */
    },
  )

  return () => {
    cancelled = true
    stop?.()
    stop = null
  }
}

/** Subscribe to drag-enter / drag-leave so the drop target can show itself. Same degradation. */
export function onDragHover(handler: (over: boolean) => void): () => void {
  const listen = api()?.event?.listen
  if (!listen) return () => {}

  const stops: Array<() => void> = []
  let cancelled = false
  const sub = (event: string, over: boolean) =>
    void listen(event, () => handler(over)).then(
      (unlisten) => (cancelled ? unlisten() : stops.push(unlisten)),
      () => {},
    )

  sub('tauri://drag-enter', true)
  sub('tauri://drag-leave', false)
  // A completed drop ends the hover as well; the drop handler does the real work.
  sub('tauri://drag-drop', false)

  return () => {
    cancelled = true
    for (const s of stops) s()
    stops.length = 0
  }
}

let tokenOnce: Promise<string | null> | null = null

/**
 * The launch token the shell minted for this run (security S-6), or `null` in a browser. Asked
 * once; a refused command also resolves to `null`, and the API's 401 then names the problem.
 */
export function launchToken(): Promise<string | null> {
  if (tokenOnce) return tokenOnce
  const invoke = api()?.core?.invoke
  tokenOnce = invoke
    ? invoke<string>('api_token').then(
        (t) => (typeof t === 'string' && t ? t : null),
        () => null,
      )
    : Promise.resolve(null)
  return tokenOnce
}

/**
 * Open the OS file or folder picker. Resolves to the chosen paths, or `null` when the user
 * cancelled **or** when there is no picker (browser). Callers must not distinguish those two by
 * catching — check `canPickFiles()` first if the difference matters to the UI.
 */
export async function pickPaths(
  opts: { directory?: boolean; multiple?: boolean; title?: string; startIn?: string | null } = {},
): Promise<string[] | null> {
  const open = api()?.dialog?.open
  if (!open) return null
  try {
    const chosen = await open({
      // Defaults to true so every pre-CS1 caller is unchanged. Settings passes false: it is
      // choosing *the* library folder, and a picker that lets you select three of them while the
      // caller silently keeps the first is a dialog that lied about what it was asking.
      multiple: opts.multiple ?? true,
      directory: opts.directory ?? false,
      title:
        opts.title ?? (opts.directory ? 'Choose a folder of documents' : 'Choose documents'),
      // Without one the system opens the last folder used, whatever it was used for (KI-87).
      ...(opts.startIn ? { defaultPath: opts.startIn } : {}),
    })
    if (chosen === null) return null
    return Array.isArray(chosen) ? chosen : [chosen]
  } catch {
    // A refused permission or a cancelled native dialog both land here. Neither is an app error.
    return null
  }
}

/** The library the backend opens (ADR-061), as the shell remembers it. */
export interface LibraryState {
  /** A backend the shell can restart. False in development, where the control is not offered. */
  bundled: boolean
  /** The open library folder, or null for the app's own. */
  data_home: string | null
  /** The library open before the last switch, or null; where *Go back* returns. */
  previous: string | null
}

/** The shell's library state, or null in a browser (no shell, nothing to switch). */
export async function libraryState(): Promise<LibraryState | null> {
  const invoke = api()?.core?.invoke
  if (!invoke) return null
  try {
    return await invoke<LibraryState>('library_state')
  } catch {
    return null
  }
}

/**
 * Open a library folder, or the app's own with null: the shell remembers it and restarts the
 * backend on it. Resolves once the new backend has been started, not once it answers; the caller
 * reloads the window and the start-up gate waits for it. Rejects with the shell's sentence.
 */
export async function openLibrary(dataHome: string | null): Promise<void> {
  const invoke = api()?.core?.invoke
  if (!invoke) throw new Error('Libraries can be switched in the installed app only.')
  await invoke<void>('open_library', { dataHome })
}

/** What the shell knows of the engine it started (ADR-062). `src-tauri/src/engine.rs` writes it. */
export interface EngineState {
  /** `development`: no engine to start, the developer runs one. `running`: started, answering or
   *  not. The others are the reasons no engine answers. */
  state: 'development' | 'running' | 'not_in_install' | 'port_taken' | 'library_missing' | 'stopped'
  /** What the system said, when it said something. */
  detail: string | null
  /** The program on the engine's port. `ours`: an engine of this app that no window uses, so it
   *  may be ended. `other_window`: the engine of another open window of this app. */
  holder: { pid: number; name: string; ours: boolean; other_window: boolean } | null
  port: number
  /** The remembered library folder, or null for the app's own. */
  library: string | null
  /** The last lines of the engine's log. */
  log: string[]
}

/** The shell's engine state, or null in a browser. */
export async function engineState(): Promise<EngineState | null> {
  const invoke = api()?.core?.invoke
  if (!invoke) return null
  try {
    return await invoke<EngineState>('engine_state')
  } catch {
    return null
  }
}

/** Called when the engine's state changes: an exit is known when it happens, not when the next
 *  request fails. Returns an unsubscribe function, always. */
export function onEngineState(handler: (s: EngineState) => void): () => void {
  const listen = api()?.event?.listen
  if (!listen) return () => {}
  let stop: (() => void) | null = null
  let cancelled = false
  void listen<EngineState>('engine-state', (e) => handler(e.payload)).then(
    (unlisten) => {
      if (cancelled) unlisten()
      else stop = unlisten
    },
    () => {},
  )
  return () => {
    cancelled = true
    stop?.()
    stop = null
  }
}

async function command(name: string, args: Record<string, unknown> = {}): Promise<void> {
  const invoke = api()?.core?.invoke
  if (!invoke) throw new Error('This works in the installed app only.')
  await invoke<void>(name, args)
}

/** End this app's engine and start it again, with a repair to carry out first or none. Resolves
 *  once it has been started, not once it answers. Rejects with the shell's sentence. */
export function restartEngine(repair: RepairAction | null = null): Promise<void> {
  return command('restart_engine', { repair })
}

/** End the engine of this app that holds the port, then start this one. The shell checks again
 *  that it is one, and refuses anything else. */
export function endPortHolder(): Promise<void> {
  return command('end_port_holder')
}

/** Tell the shell the library is open, so that an exit from here on is not taken for a library
 *  that ends the engine that opens it. */
export function libraryOpened(): void {
  if (api()?.core?.invoke) void command('library_opened').catch(() => {})
}

/** Show the engine's log in the file manager. */
export function openLogFolder(): Promise<void> {
  return command('open_log_folder')
}

/** The update check made by the shell, for when no engine answers (ADR-062 choice 2); null in a
 *  browser. The same three states as the engine's own check. */
export async function shellUpdateCheck(): Promise<Omit<UpdateStatus, 'auto_check_enabled'> | null> {
  const invoke = api()?.core?.invoke
  if (!invoke) return null
  const found = await invoke<Omit<UpdateStatus, 'auto_check_enabled' | 'checked_at'>>('check_updates')
  return { ...found, checked_at: found.state === 'unknown' ? null : new Date().toISOString() }
}

const REPAIR_KEY = 'provenote-repair-asked'

/** Remember, across the reload a repair needs, that one was asked for, so its outcome is shown
 *  once the engine answers. Session storage, as for a library switch. */
export function markRepair(): void {
  try {
    sessionStorage.setItem(REPAIR_KEY, '1')
  } catch {
    // No storage: the outcome is on the Storage page all the same.
  }
}

/** Whether a repair was asked for before this reload; asking forgets it. */
export function takeRepairMark(): boolean {
  try {
    const asked = sessionStorage.getItem(REPAIR_KEY) !== null
    sessionStorage.removeItem(REPAIR_KEY)
    return asked
  } catch {
    return false
  }
}

/** Open a library without the engine's look at it first (for when none answers) and load the window
 *  again on it. The shell still refuses a folder that holds no library. */
export async function switchLibrary(dataHome: string | null): Promise<void> {
  markLibrarySwitch(dataHome)
  try {
    await openLibrary(dataHome)
  } catch (e) {
    clearLibrarySwitch()
    throw e
  }
  window.location.reload()
}

/**
 * The installed app's version, read from the shell (`core:app:default` allows it), so Settings can
 * show it before the engine answers (KI-106). Null in a browser or when the shell refuses.
 */
export async function appVersion(): Promise<string | null> {
  const getVersion = api()?.app?.getVersion
  if (!getVersion) return null
  try {
    return await getVersion()
  } catch {
    return null
  }
}

/**
 * Open a release page in the default browser (Settings > General > Updates, KI-105). In the
 * window a link opens nothing, so the shell opens it, and it opens this repository's release pages
 * only: anything else becomes the latest-release page (`open_release_page`, lib.rs). In a browser
 * (the dev loop) a new tab. Rejects with the shell's sentence when the browser cannot be started.
 */
export async function openReleasePage(url: string): Promise<void> {
  const invoke = api()?.core?.invoke
  if (!invoke) {
    globalThis.open?.(url, '_blank', 'noopener,noreferrer')
    return
  }
  await invoke<void>('open_release_page', { url })
}

/**
 * Open where a reference can be looked for (*Find on the web*, ROADMAP 122) in the default
 * browser: a DOI's page, an arXiv page or a title search. The shell opens those three sites only
 * and refuses any other address (`open_reference_page`, lib.rs). In a browser (the dev loop) a new
 * tab. Rejects with the shell's sentence.
 */
export async function openReferencePage(url: string): Promise<void> {
  const invoke = api()?.core?.invoke
  if (!invoke) {
    globalThis.open?.(url, '_blank', 'noopener,noreferrer')
    return
  }
  await invoke<void>('open_reference_page', { url })
}

const SWITCH_KEY = 'provenote-library-switch'

/**
 * Remember, across the reload a switch needs, which library was just asked for, so the start-up
 * gate can offer *Go back* if it never answers (ADR-061 choice 7). Session storage: the marker
 * belongs to this window's switch and dies with it. Storage that refuses is not an error.
 */
export function markLibrarySwitch(dataHome: string | null): void {
  try {
    sessionStorage.setItem(SWITCH_KEY, dataHome ?? '')
  } catch {
    // No storage: a stalled switch then shows the ordinary start-up message.
  }
}

/** The library a switch just asked for ('' for the app's own), or null when none is pending. */
export function pendingLibrarySwitch(): string | null {
  try {
    return sessionStorage.getItem(SWITCH_KEY)
  } catch {
    return null
  }
}

export function clearLibrarySwitch(): void {
  try {
    sessionStorage.removeItem(SWITCH_KEY)
  } catch {
    // Nothing to clear.
  }
}

// ---- The window's own title bar (ADR-065) ---------------------------------------------------
//
// On Windows the window has no native frame (`tauri.windows.conf.json`), so the top bar draws
// minimise, maximise/restore and close itself (`shell/WindowControls.svelte`), and its empty space
// drags the window (`data-tauri-drag-region`, handled by Tauri's own injected script). Everything
// here degrades like the rest of this module: in a browser, or in a window that keeps its native
// frame (macOS, Linux), there is nothing to draw and every call is a no-op.

function currentWindow(): TauriWindowHandle | null {
  const get = api()?.window?.getCurrentWindow
  if (typeof get !== 'function') return null
  try {
    return get()
  } catch {
    return null
  }
}

/** True only when the app must draw its own window controls: inside the Tauri window, and the
 *  window has no native frame. A refused or failed question answers false: the native frame, if
 *  any, then stays the way out, and no control is drawn that could not work. */
export async function drawsOwnWindowControls(): Promise<boolean> {
  const w = currentWindow()
  if (!w) return false
  try {
    return (await w.isDecorated()) === false
  } catch {
    return false
  }
}

/** Whether the window fills the screen (maximised), or false when that cannot be asked. */
export async function isWindowMaximized(): Promise<boolean> {
  const w = currentWindow()
  if (!w) return false
  try {
    return (await w.isMaximized()) === true
  } catch {
    return false
  }
}

// A refused window command changes nothing on screen, which is the honest result: no try/catch at
// the caller, and no unhandled rejection in the console.
const ignore = (): void => {}

export function minimizeWindow(): void {
  currentWindow()?.minimize().catch(ignore)
}

export function toggleMaximizeWindow(): void {
  currentWindow()?.toggleMaximize().catch(ignore)
}

/** Close the window the way the native close button does: the shell's exit then ends the
 *  backend (`lib.rs`, `RunEvent::Exit`). */
export function closeWindow(): void {
  currentWindow()?.close().catch(ignore)
}

/** Subscribe to a Tauri window event; same always-returns-an-unsubscribe contract as above. */
function subscribe(start: (w: TauriWindowHandle) => Promise<() => void>): () => void {
  const w = currentWindow()
  if (!w) return () => {}
  let stop: (() => void) | null = null
  let cancelled = false
  start(w).then(
    (unlisten) => {
      if (cancelled) unlisten()
      else stop = unlisten
    },
    ignore,
  )
  return () => {
    cancelled = true
    stop?.()
    stop = null
  }
}

/** Called after every resize, which is how maximise and restore (by any route: a button, a
 *  double-click, Win+Up, a drag to the screen's edge) reach the maximise button's icon. */
export function onWindowResized(handler: () => void): () => void {
  return subscribe((w) => w.onResized(() => handler()))
}

/** Called when the window gains or loses the system's focus (not the page's: a focused frame
 *  inside the page still counts as the window being active). */
export function onWindowFocusChanged(handler: (focused: boolean) => void): () => void {
  return subscribe((w) => w.onFocusChanged((e) => handler(e.payload === true)))
}

// ---- Zoom -----------------------------------------------------------------------------------
//
// The window's own hotkeys (`zoomHotkeysEnabled`) are left off: they cannot say how far they went
// and forget it at the next launch. The app takes the keys and sets the level itself, which needs
// one permission, `core:webview:allow-set-webview-zoom`.

/** True where the app sets the zoom: in its own window. In a browser the browser's zoom works. */
export function canZoom(): boolean {
  return typeof api()?.webview?.getCurrentWebview === 'function'
}

/** Zoom the window's content (1 is 100 %). False when there is no window to ask, or it refused. */
export async function setWindowZoom(factor: number): Promise<boolean> {
  try {
    const webview = api()?.webview?.getCurrentWebview()
    if (!webview) return false
    await webview.setZoom(factor)
    return true
  } catch {
    return false
  }
}
