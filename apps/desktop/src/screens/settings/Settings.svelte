<script lang="ts">
  // Settings: a window of its own over the app, with a list of pages on the left, a search box above
  // it, and one page at a time. Each page is a file beside this one; the pages and what the search
  // finds are data in `lib/settings/sections.ts`. This file keeps what spans pages: `/api/settings`
  // and the update status, the run Documents starts, the dialogs pages ask for (mounted here,
  // outside the window), and what a page shows between visits.
  import type { Settings, IngestStatus, RagOverrides, UpdateStatus } from '../../lib/core/types'
  import {
    getSettings,
    setSourceDir,
    startIngest,
    startIngestNewOnly,
    getUpdateStatus,
  } from '../../lib/core/api'
  import { onDestroy, onMount, tick, untrack } from 'svelte'
  import Icon from '../../shell/Icon.svelte'
  import {
    libraryState,
    markLibrarySwitch,
    openLibrary,
    pickPaths,
    switchLibrary,
    type LibraryState,
  } from '../../lib/core/tauri'
  import ConfirmDialog from '../../shell/ConfirmDialog.svelte'
  import Mcp from './Mcp.svelte'
  import Dialog from '../../shell/Dialog.svelte'
  import { indexLocked, ingestRun, noteIngestStarted, useRunEnd } from '../../lib/core/ingest.svelte'
  import GettingStarted from './GettingStarted.svelte'
  import Documents from './Documents.svelte'
  import ProviderSetup from './ProviderSetup.svelte'
  import Retrieval from './Retrieval.svelte'
  import General from './General.svelte'
  import Storage from './Storage.svelte'
  import Updates from './Updates.svelte'
  import ReindexFolder from './ReindexFolder.svelte'
  import OpenLibrary from './OpenLibrary.svelte'
  import {
    SETTINGS_SECTIONS,
    findSettings,
    initialSection,
    pageLabel,
    sectionBadge,
    sectionGroups,
    type SettingsSectionId,
  } from '../../lib/settings/sections'
  import { folderAbove } from '../../lib/settings/library'
  import { outstandingSteps } from '../../lib/settings/setup'
  import { landOn } from '../../lib/shell/landOn'
  import { engineAnswers, libraryWait, shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  // `onCorpusChanged` re-reads /api/health after a provider switch. The end of an ingest reaches App
  // through `ingestRun.completedRuns`, which also holds when this panel has been closed.
  // `overrides` is bindable — the RAG sandbox (Retrieval) mutates it directly; the session-scoped
  // state itself lives in App.svelte (ADR-010: in-memory only, cleared on restart).
  let {
    onClose,
    onCorpusChanged,
    overrides = $bindable(),
  }: {
    onClose: () => void
    onCorpusChanged: () => void
    overrides: RagOverrides
  } = $props()

  // The page shown. Seeded from `shell.setup`, which App has *already* loaded for the chat pane's
  // setup banner, so a fresh install opens on the checklist instead of opening on Documents and
  // jumping there a moment later when a fetch of our own lands.
  const groups = sectionGroups()
  const setupStepsLeft = $derived(outstandingSteps(shell.setup).length)
  let active = $state<SettingsSectionId>(
    shell.settingsSection ??
      initialSection(outstandingSteps(shell.setup).length, ingestRun.status?.state === 'running'),
  )
  shell.settingsSection = null
  const openAt = shell.settingsAnchor
  shell.settingsAnchor = null
  const page = $derived(SETTINGS_SECTIONS.find((s) => s.id === active) ?? SETTINGS_SECTIONS[0])

  // While something is typed, the pane lists what matches and no page is marked as the one shown.
  let query = $state('')
  const searching = $derived(query.trim() !== '')
  const found = $derived(findSettings(query))

  let searchEl = $state<HTMLInputElement | null>(null)
  let navEl = $state<HTMLElement | null>(null)
  let paneEl = $state<HTMLElement | null>(null)
  let panelEl = $state<HTMLDivElement | null>(null)

  // Keys work the moment the window opens: typing searches, Tab walks the pages.
  onMount(() => {
    searchEl?.focus()
    if (openAt && paneEl) stopLanding = landOn(paneEl, openAt)
  })
  let stopLanding = (): void => {}

  // Opens a page at its top, or at one of its rows, which is lit for a moment so the eye lands on
  // it. The button pressed may go away with the page it sat on, and focus would leave with it.
  async function openPage(id: SettingsSectionId, anchor: string | null = null): Promise<void> {
    active = id
    query = ''
    await tick()
    if (!panelEl?.contains(document.activeElement)) paneEl?.focus()
    // Only bites where the list is a scrolling strip (a narrow window).
    navEl?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    stopLanding()
    if (!paneEl) return
    paneEl.scrollTop = 0
    if (anchor) stopLanding = landOn(paneEl, anchor)
  }

  function onSearchKey(e: KeyboardEvent): void {
    if (e.key === 'Enter' && found.length > 0) {
      e.preventDefault()
      void openPage(found[0].page, found[0].anchor)
    } else if (e.key === 'Escape' && query !== '') {
      e.preventDefault() // the first Esc empties the box, the next closes the window
      query = ''
    }
  }

  let settings = $state<Settings | null>(null)
  let loadError = $state<string | null>(null)
  let loading = $state(false)

  // What a page shows between visits. One page is mounted at a time, so anything that must still be
  // there when the person comes back (a request in flight, its error line) is held here for as
  // long as the window is open, and the page that shows it writes it back through `bind:`.
  //
  // Storage: the keyword index's Rebuild (ADR-037).
  let reindexing = $state(false)
  let reindexError = $state<string | null>(null)
  // Retrieval: the saved answer-epistemics default (ADR-027 D2).
  let markersBusy = $state(false)
  let markersError = $state<string | null>(null)
  // General: the export of every conversation.
  let exporting = $state(false)
  let exportError = $state<string | null>(null)
  // Updates (ADR-044), null until the first read.
  let update = $state<UpdateStatus | null>(null)
  let updateBusy = $state(false)
  let updateError = $state<string | null>(null)

  // Documents: the folder field and the run it starts.
  let dir = $state('')
  let requesting = $state(false) // the folder is being saved and the run asked for
  // The run lives on the server and `ingestRun` follows it, so this panel holds none of it: closing
  // loses nothing, and reopening mid-run shows the same run. A run can take hours; nothing here may
  // keep the panel open for it.
  const busy = $derived(indexLocked(requesting, ingestRun.status))
  let actionError = $state<string | null>(null)
  let ingest = $state<IngestStatus | null>(null) // how the last run this panel watched ended

  let cancelled = false
  onDestroy(() => {
    cancelled = true
    stopLanding()
  })

  void load()

  // KI-93: opened before the library is open, the first read fails, and it used to be the only one.
  // It is made again when the library opens, so the open page fills in place; the update status
  // needs the engine only, so it is read as soon as that answers. Only the shell's state is
  // tracked: a read that fails on a running engine must not loop.
  $effect(() => {
    if (shell.status !== 'ready') return
    untrack(() => {
      if (!settings && !loading) void load()
    })
  })
  $effect(() => {
    if (engineAnswers()) untrack(() => void (update ?? loadUpdate()))
  })

  useRunEnd((s) => {
    ingest = s
    void load(true) // refresh this panel's chunk_count; a blip here stays non-fatal
  })

  // `silent` post-ingest refreshes don't raise the fatal panel-level loadError: a transient blip
  // on the refresh must not collapse the panel + erase the "✓ indexed" confirmation (the header
  // was already updated via onCorpusChanged). Default-valued param, not optional — Svelte 5's TS
  // strip rejects `?:` here.
  async function load(silent = false): Promise<void> {
    loading = true
    try {
      const s = await getSettings()
      if (cancelled) return
      settings = s
      loadError = null
      if (!dir) dir = s.source_dir
    } catch (e) {
      if (!silent) loadError = String(e)
    } finally {
      loading = false
    }
  }

  // ADR-044: free in the default configuration: this reads the cached answer and only touches the
  // network if the person opted in and a check is due. Apart from the settings, and silent: no
  // red error for a background read nobody asked for; the page says what it does not know.
  async function loadUpdate(): Promise<void> {
    try {
      const u = await getUpdateStatus()
      if (!cancelled) update = u
    } catch {
      // Leave `update` null rather than inventing a state.
    }
  }

  // Re-index asks first (the user, 2026-11-04): how many files it reads, roughly how long, and
  // whether to take only the new ones. A first index has nothing indexed to skip and no measured
  // speed, so it starts at once, as before.
  // A rebuilt library is empty, so App opens this window with the question asked (ADR-062).
  let reindexOpen = $state(shell.reindexAsked)
  shell.reindexAsked = false

  async function onIndexClick(): Promise<void> {
    const target = dir.trim()
    if (!target || busy || !settings) return
    if (settings.chunk_count === 0) {
      void indexFolder()
      return
    }
    // The plan counts the saved folder, so a folder typed but not saved is saved first.
    if (target !== settings.source_dir) {
      try {
        settings = await setSourceDir(target)
      } catch (e) {
        actionError = String(e)
        return
      }
    }
    reindexOpen = true
  }

  function confirmReindex(onlyNew: boolean): void {
    reindexOpen = false
    void indexFolder(onlyNew)
  }

  // One low-friction action: validate+persist the folder, then re-index it. Saving first
  // means a bad path surfaces the backend's 400 before any ingest starts (inform-don't-corrupt).
  async function indexFolder(onlyNew = false): Promise<void> {
    const target = dir.trim()
    if (!target || busy) return
    requesting = true
    actionError = null
    ingest = null
    try {
      settings = await setSourceDir(target)
      const started = onlyNew ? await startIngestNewOnly() : await startIngest()
      // Without this a short run can end between two idle polls: the watcher never sees it running
      // and no completion fires, which nothing else covers once this panel has closed.
      noteIngestStarted(started.source_dir)
    } catch (e) {
      actionError = String(e)
    } finally {
      requesting = false
    }
  }

  // Feedback always refers to the path it was produced for — drop a stale ✓ / error once the
  // user edits the folder, so it never sits next to a path it no longer describes.
  function clearFeedback(): void {
    ingest = null
    actionError = null
  }

  // ADR-061: another library folder opens where it is. The shell restarts the backend on it, so
  // the control exists only where there is a shell with a backend to restart (choice 9).
  let libState = $state<LibraryState | null>(null)
  void libraryState().then((s) => (libState = s))
  let libraryToOpen = $state<string | null>(null)
  let confirmOwnLibrary = $state(false)
  let libraryError = $state<string | null>(null)

  async function chooseLibrary(): Promise<void> {
    libraryError = null
    const picked = await pickPaths({
      directory: true,
      multiple: false,
      title: 'Choose a library folder (the one holding library.db)',
      startIn: folderAbove(settings?.data_home ?? libState?.data_home ?? null),
    })
    if (!picked?.[0]) return
    // The check of the folder is the engine's; with none answering, the shell's own refusal of a
    // folder that holds no library has to do.
    if (engineAnswers()) libraryToOpen = picked[0]
    else await switchLibrary(picked[0]).catch((e: unknown) => (libraryError = String(e)))
  }

  async function useOwnLibrary(): Promise<void> {
    confirmOwnLibrary = false
    try {
      markLibrarySwitch(null)
      await openLibrary(null)
      window.location.reload()
    } catch (e) {
      libraryError = String(e)
    }
  }
</script>

<!-- A movable window on the shared frame (shell/Dialog.svelte): Esc, the backdrop and its ✕ close it,
     and Tab stays inside. The questions it opens below (Re-index, Open library, the own-library
     confirm) are dialogs of their own, so Esc answers them first. -->
<Dialog shape="window" label="Settings" width="61.25rem" height="47.5rem" bind:frame={panelEl} {onClose}>
  <div class="settings"><div class="cols">
    <!-- Plain navigation, deliberately NOT `role="tablist"`: tabs come with a keyboard contract
         (roving tabindex, arrow keys), and a list that claims the role without honouring it is
         worse for a screen-reader user than one that never claimed it. -->
    <nav class="pages" aria-label="Settings pages" bind:this={navEl}>
      <div class="search">
        <Icon name="search" size={14} />
        <input
          type="search"
          bind:this={searchEl}
          bind:value={query}
          onkeydown={onSearchKey}
          placeholder="Search settings"
          aria-label="Search settings"
          autocomplete="off"
          spellcheck="false"
        />
      </div>
      <div class="list">
        {#each groups as g (g.group)}
          {#if g.group}<span class="group">{g.group}</span>{/if}
          {#each g.sections as s (s.id)}
            {@const badge = sectionBadge(s.id, setupStepsLeft)}
            <button
              type="button"
              aria-current={!searching && active === s.id ? 'page' : undefined}
              onclick={() => void openPage(s.id)}
              use:tooltip={s.blurb}
            >
              <Icon name={s.icon} size={15} />
              <span class="name">{s.label}</span>
              {#if badge}
                <span class="badge" aria-label="{badge} setup {badge === '1' ? 'step' : 'steps'} left">{badge}</span>
              {/if}
            </button>
          {/each}
        {/each}
      </div>
    </nav>

    <div class="pane" tabindex="-1" bind:this={paneEl}>
      {#if searching}
        <div class="lead" aria-live="polite">
          <h3>Search</h3>
          <p>
            {found.length === 0
              ? `No setting matches “${query.trim()}”.`
              : `${found.length} setting${found.length === 1 ? '' : 's'}. Enter opens the first.`}
          </p>
        </div>
        {#if found.length > 0}
          <div class="set-box">
            {#each found as e (e.anchor)}
              <button class="set-row hit" type="button" onclick={() => void openPage(e.page, e.anchor)} use:tooltip={`Open ${pageLabel(e.page)} at this setting`}>
                <span class="set-name">{e.label}</span>
                <span class="set-hint">{pageLabel(e.page)}</span>
              </button>
            {/each}
          </div>
        {/if}
      {:else}
        <!-- aria-live on the title, not the pane: announcing a whole page on every press would
             talk over the person, while the title is exactly "which page am I on now". -->
        <div class="lead" aria-live="polite">
          <h3>{page.label}</h3>
          <p>{page.blurb}</p>
        </div>

        <!-- The pages that need no open library come first: the checklist, the engines, what the
             shell knows of the library, the theme and the update check are whole while it opens. -->
        {#if active === 'setup'}
          <GettingStarted onOpen={openPage} />
        {:else if active === 'models'}
          <!-- A switch changes the model the status bar names and the one Retrieval lists, so both
               are read again. -->
          <ProviderSetup
            onProviderChanged={() => {
              void load(true)
              onCorpusChanged()
            }}
          />
        {:else if active === 'programs'}
          <Mcp />
        {:else if active === 'storage'}
          <Storage
            bind:settings
            bind:reindexing
            bind:reindexError
            {busy}
            {libState}
            {libraryError}
            onOpenAnotherLibrary={chooseLibrary}
            onUseOwnLibrary={() => (confirmOwnLibrary = true)}
          />
        {:else if active === 'general'}
          <General bind:exporting bind:exportError />
        {:else if active === 'updates'}
          <Updates bind:update bind:updateBusy bind:updateError />
        {:else if !settings}
          {#if shell.status !== 'ready'}
            <p class="muted wait" role="status">{libraryWait()}</p>
            {#if active === 'documents' && shell.opening?.status === 'repair'}
              <button class="btn again" type="button" onclick={() => void openPage('storage', 'repair')} use:tooltip={'See what can be done, on the Storage page'}>Storage: Repair</button>
            {/if}
          {:else if loading || !loadError}
            <p class="muted wait" role="status">Loading…</p>
          {:else}
            <p class="set-err" role="alert">Couldn't load settings: {loadError}</p>
            <button class="btn again" type="button" onclick={() => void load()} use:tooltip={'Read the settings from the engine again'}>Try again</button>
          {/if}
        {:else if active === 'documents'}
          <Documents
            {settings}
            bind:dir
            {busy}
            {ingest}
            {actionError}
            onIndex={onIndexClick}
            onFolderEdit={clearFeedback}
            {onClose}
          />
        {:else}
          <Retrieval bind:settings bind:overrides bind:markersBusy bind:markersError />
        {/if}
      {/if}
    </div>
  </div></div>
</Dialog>

{#if libraryToOpen}
  <OpenLibrary folder={libraryToOpen} onClose={() => (libraryToOpen = null)} />
{/if}

{#if confirmOwnLibrary}
  <ConfirmDialog
    title="Switch to the app's own library?"
    body="The app restarts its engine on its own library. This library stays as it is, and Open another library… brings it back."
    confirmLabel="Switch"
    tone="default"
    onConfirm={() => void useOwnLibrary()}
    onClose={() => (confirmOwnLibrary = false)}
  />
{/if}

{#if reindexOpen && settings}
  <ReindexFolder
    folder={settings.source_dir}
    onConfirm={confirmReindex}
    onClose={() => (reindexOpen = false)}
  />
{/if}

<style>
  /* The layout follows the window's own width, which the person sets, not the screen's. */
  .settings {
    container: settings / inline-size;
    flex: 1;
    min-height: 0;
  }
  .cols {
    height: 100%;
    display: flex;
  }
  .pages {
    flex: none;
    width: 13.75rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    padding: 0.75rem 0.6rem;
    border-right: 1px solid var(--border);
    background: var(--surface);
  }
  .search {
    flex: none;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0 0.55rem;
    border: 1px solid var(--field-border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--fg-2);
  }
  .search:focus-within {
    border-color: var(--accent);
  }
  .search input {
    flex: 1;
    min-width: 0;
    padding: 0.4rem 0;
    border: none;
    outline: none;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-sm);
  }
  .list {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
    overflow-y: auto;
  }
  .group {
    padding: 0.7rem 0.6rem 0.2rem;
    font-size: var(--text-sm);
    font-weight: 600;
    color: color-mix(in srgb, var(--fg) 60%, var(--fg-2));
  }
  .list button {
    flex: none;
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-height: 2.1rem;
    padding: 0 0.6rem;
    border: none;
    border-radius: 8px;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-md);
    text-align: left;
    cursor: pointer;
  }
  .list button:hover {
    background: var(--surface-2);
  }
  .list button[aria-current='page'] {
    background: var(--accent-fill);
    color: var(--accent-fill-fg);
  }
  .list button:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }
  .name {
    flex: 1;
    min-width: 0;
  }
  .badge {
    flex: none;
    padding: 0.2rem 0.4rem;
    border-radius: 999px;
    background: var(--accent-fill);
    color: var(--accent-fill-fg);
    font-size: var(--text-xs);
    font-weight: 600;
    line-height: 1;
  }
  [aria-current='page'] .badge {
    background: var(--accent-fill-fg);
    color: var(--accent-fill);
  }
  .pane {
    flex: 1;
    min-width: 0;
    padding: 1.1rem 1.4rem 1.6rem;
    overflow-y: auto;
    outline: none;
  }
  .lead {
    margin-bottom: 1.1rem;
  }
  .lead h3 {
    margin: 0;
    font-size: var(--text-title);
  }
  .lead p {
    margin: 0.2rem 0 0;
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
  .hit {
    width: 100%;
    justify-content: space-between;
    border-width: 0;
    background: none;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .hit + .hit {
    border-top: 1px solid var(--border);
  }
  .hit:hover,
  .hit:focus-visible {
    background: var(--surface-2);
    outline: none;
  }
  .wait {
    margin: 0;
    font-size: var(--text-sm);
  }
  .again {
    margin-top: 0.7rem;
  }
  /* A row the search opened: lit, then back to itself. */
  .pane :global(.set-found) {
    animation: found 1.6s ease-out;
  }
  /* Less motion: lit for the same time, then off, with no fade (the end removes the class). */
  @media (prefers-reduced-motion: reduce) {
    .pane :global(.set-found) {
      animation-timing-function: steps(1);
    }
  }
  @keyframes found {
    from {
      background: color-mix(in srgb, var(--accent) 28%, transparent);
    }
  }
  /* Narrow: the list becomes a scrolling strip above the page. Same buttons, same order. */
  @container settings (max-width: 36rem) {
    .cols {
      flex-direction: column;
    }
    .pages {
      width: auto;
      border-right: none;
      border-bottom: 1px solid var(--border);
    }
    .list {
      flex: none;
      flex-direction: row;
      overflow-x: auto;
    }
    .group {
      display: none;
    }
    .name {
      white-space: nowrap;
    }
    .pane {
      min-height: 0;
      padding: 0.9rem 0.9rem 1.2rem;
    }
    /* A choice of three stays on one line at the largest text size. */
    .pane :global(.set-choice button) {
      padding-inline: 0.5rem;
    }
  }
</style>
