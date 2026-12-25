<script lang="ts">
  // Settings > Storage: which library is open and the way to another one (ADR-061), then what it
  // holds, the disk it takes and its keyword index with *Rebuild* (ADR-037). Between them, *Repair*
  // (ADR-062), which draws itself.
  //
  // The library row needs the shell only, so it is there while a library is opening and when one
  // cannot be opened: that is when a person most needs it. The window opens the two dialogs it
  // asks for, and holds the Rebuild's state, which it keeps while another page shows.
  import type { Settings } from '../../lib/core/types'
  import { reindexKeywords } from '../../lib/core/api'
  import type { LibraryState } from '../../lib/core/tauri'
  import Icon from '../../shell/Icon.svelte'
  import Repair from './Repair.svelte'
  import { plural } from '../../lib/library/summary'
  import { describeIndex, formatBytes, perDocument } from '../../lib/settings/corpus'
  import { engineAnswers, libraryWait, shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    settings = $bindable(),
    reindexing = $bindable(),
    reindexError = $bindable(),
    busy,
    libState,
    libraryError,
    onOpenAnotherLibrary,
    onUseOwnLibrary,
  }: {
    /** Null until the library is open. */
    settings: Settings | null
    /** The keyword index's Rebuild is out, and how it failed. */
    reindexing: boolean
    reindexError: string | null
    /** A run is going, so the library cannot be changed under it. */
    busy: boolean
    /** The library the shell opened; `bundled` is false where the shell cannot restart one. */
    libState: LibraryState | null
    libraryError: string | null
    onOpenAnotherLibrary: () => Promise<void>
    /** Ask before switching to the app's own library. */
    onUseOwnLibrary: () => void
  } = $props()

  // The index's states say materially different things, and one of them (`unavailable`) means
  // retrieval is running on one arm (ADR-038).
  const corpus = $derived(settings?.corpus ?? null)
  const index = $derived(corpus ? describeIndex(corpus) : null)
  // The engine names the folder it has open; before it does, the shell knows which one it asked for.
  const folder = $derived(settings?.data_home ?? libState?.data_home ?? null)
  const own = $derived(libState !== null && libState.bundled && libState.data_home === null)

  // Non-destructive and bounded (the index is derived data the next launch would rebuild anyway),
  // so no confirmation step: inform, don't block. The response carries refreshed settings, so the
  // page updates without a second request.
  async function rebuildIndex(): Promise<void> {
    if (reindexing) return
    reindexing = true
    reindexError = null
    try {
      settings = await reindexKeywords()
    } catch (e) {
      reindexError = String(e)
    } finally {
      reindexing = false
    }
  }
</script>

<h4 class="set-head">Open library</h4>
<div class="set-box">
  <div class="set-row" data-set="library">
    <div class="set-what">
      <span class="set-name">{own ? "The app's own library" : 'Library folder'}</span>
      {#if folder}
        <p class="set-path path">{folder}</p>
      {:else if !settings}
        <p class="set-hint">Its path shows here once it is open.</p>
      {/if}
      {#if libState?.bundled}
        <p class="set-hint">
          A library indexed elsewhere on this computer opens where it is; nothing is copied.
        </p>
      {/if}
      {#if libraryError}<p class="set-err" role="alert">{libraryError}</p>{/if}
    </div>
    {#if libState?.bundled}
      <div class="set-control">
        {#if libState.data_home}
          <button class="btn" type="button" onclick={onUseOwnLibrary} disabled={busy} use:tooltip={busy ? 'Waits for the indexing run to end' : 'Switch back to the library this app keeps for itself'}>
            Use the app's own library
          </button>
        {/if}
        <button class="btn" type="button" onclick={() => void onOpenAnotherLibrary()} disabled={busy} use:tooltip={busy ? 'Waits for the indexing run to end' : 'Switch to a library kept in another folder'}>
          <Icon name="folder" size={14} /> Open another library…
        </button>
      </div>
    {/if}
  </div>
</div>

{#if engineAnswers()}<Repair {busy} canRestart={libState?.bundled ?? false} />{/if}

<h4 class="set-head">What it holds</h4>
{#if corpus && index}
  <div class="set-box">
    <div class="set-row" data-set="contents">
      <div class="set-what"><span class="set-name">Documents</span></div>
      <div class="set-control">
        {plural(corpus.documents, 'document', 'documents')} · {plural(corpus.chunks, 'chunk', 'chunks')}
      </div>
    </div>
    <div class="set-row" data-set="search-model">
      <div class="set-what">
        <span class="set-name">Search model</span>
        <p class="set-hint">Finds the passages for a question. It runs on this computer.</p>
      </div>
      <div class="set-control">{settings?.embedding_model}</div>
    </div>
    <div class="set-row" data-set="disk">
      <div class="set-what"><span class="set-name">Disk space</span></div>
      <div class="set-control">
        {formatBytes(corpus.disk.total_bytes)}
        {#if perDocument(corpus.disk.total_bytes, corpus.documents)}
          <span class="muted">· {perDocument(corpus.disk.total_bytes, corpus.documents)}</span>
        {/if}
      </div>
    </div>
    <div class="set-row" data-set="keyword-index">
      <div class="set-what">
        <span class="set-name">Keyword index</span>
        <p class={index.degraded ? 'set-warn' : 'set-hint'}>{index.memory}</p>
        {#if reindexError}<p class="set-err" role="alert">{reindexError}</p>{/if}
      </div>
      <div class="set-control">
        <span class:degraded={index.degraded}>{index.label}</span>
        <button class="btn" type="button" onclick={rebuildIndex} disabled={!index.rebuildable || reindexing || busy} use:tooltip={index.rebuildable ? 'Build the keyword index again from the indexed text; no file is read again' : 'Nothing to index yet: add documents first'}>
          {reindexing ? 'Rebuilding…' : 'Rebuild'}
        </button>
      </div>
    </div>
  </div>
{:else}
  <p class="muted wait" role="status">{shell.status === 'ready' ? 'Loading…' : libraryWait()}</p>
{/if}

<style>
  .path {
    margin: 0.1rem 0 0;
  }
  .wait {
    margin: 0;
    font-size: var(--text-sm);
  }
  .degraded {
    color: var(--warn-fg);
    font-weight: 600;
  }
</style>
