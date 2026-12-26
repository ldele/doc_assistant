<script lang="ts">
  // Settings > Documents: the folder documents are kept in, *Index* / *Re-index* with the run's
  // line, *Manage files*, and the letter-spacing ignore list. What the library holds and where it is
  // sit on the Storage page.
  //
  // The window holds what this page shows between visits, since leaving unmounts it: the folder
  // typed, the last run's result and its error line. It also starts the run, because the question
  // a re-index asks is mounted there. This file owns the folder picker and *View indexing*.
  import type { IngestStatus, Settings } from '../../lib/core/types'
  import { canPickFiles, pickPaths } from '../../lib/core/tauri'
  import { ingestRun, openIndexing } from '../../lib/core/ingest.svelte'
  import Icon from '../../shell/Icon.svelte'
  import ManageFiles from './ManageFiles.svelte'
  import SpacingIgnoreList from './SpacingIgnoreList.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    settings,
    dir = $bindable(),
    busy,
    ingest,
    actionError,
    onIndex,
    onFolderEdit,
    onClose,
  }: {
    settings: Settings
    /** The folder field, seeded from the saved folder. */
    dir: string
    /** A run is being asked for or is running, so the folder and its actions are locked. */
    busy: boolean
    /** How the last run this window watched ended. */
    ingest: IngestStatus | null
    actionError: string | null
    /** Index the folder, or ask first when it would re-index. */
    onIndex: () => Promise<void>
    /** The folder changed: drop the result and error written for the old one. */
    onFolderEdit: () => void
    onClose: () => void
  } = $props()

  const indexed = $derived(settings.chunk_count > 0)

  function viewIndexing(): void {
    onClose()
    openIndexing()
  }

  let picking = $state(false) // the OS folder picker is open, so Browse can't be double-fired

  /**
   * CS1 — choose the folder with the OS picker instead of pasting a path.
   *
   * Fills the field rather than saving directly: the text input stays the override, and the person
   * still confirms with the same button they would have used after typing. `pickPaths` resolves to
   * `null` for a cancel *and* for "no picker at all", which is why the button is only rendered when
   * `canPickFiles()` — the two cases are indistinguishable here by design.
   */
  async function browseForFolder(): Promise<void> {
    if (picking) return
    picking = true
    try {
      const chosen = await pickPaths({
        directory: true,
        multiple: false,
        title: 'Choose the folder Provenote keeps your documents in',
      })
      if (chosen && chosen.length > 0) {
        dir = chosen[0]
        onFolderEdit()
      }
    } finally {
      picking = false
    }
  }

  function onInputKey(e: KeyboardEvent): void {
    if (e.key === 'Enter') {
      e.preventDefault()
      void onIndex() // self-guards on empty / busy; a Re-index asks first
    }
  }
</script>

<h4 class="set-head">Your documents</h4>
<div class="set-box">
  <!-- CS2 — this folder is *where Provenote keeps the documents you add*, not "the folder holding
       your documents" (AD3b: documents are copied here, or referenced where they live). Indexing
       a folder wholesale still works. KI-87: it is never called the *library* folder; that is the
       one holding library.db, on the Storage page. -->
  <div class="set-row stack" data-set="folder">
    <label class="set-name" for="src">Documents folder</label>
    <p class="set-hint">
      Where Provenote keeps the documents you add. Anything already in it can be indexed here too.
      Supported: {settings.supported_formats}.
    </p>
    <!-- CS1 — the picker is the primary route; the text field stays as an override, because a
         path typed or pasted from elsewhere is a real workflow and a picker cannot express one
         that does not exist yet (which the warning below is about). In a browser there is no
         picker, so the button is not rendered at all rather than rendered dead. -->
    <div class="srcrow">
      <input
        id="src"
        class="set-input"
        type="text"
        bind:value={dir}
        oninput={onFolderEdit}
        onkeydown={onInputKey}
        spellcheck="false"
        placeholder="C:\path\to\your\documents"
        disabled={busy}
      />
      {#if canPickFiles()}
        <button class="btn browse" onclick={browseForFolder} disabled={busy || picking} type="button" use:tooltip={'Pick the folder in a file dialog'}>
          <Icon name="folder" size={14} />
          {picking ? 'Choosing…' : 'Browse…'}
        </button>
      {/if}
    </div>
    {#if settings.source_dir && !settings.source_dir_exists}
      <p class="set-warn">
        <Icon name="triangle-alert" size={14} /> The saved folder doesn't exist yet:
        <span class="set-path">{settings.source_dir}</span>
      </p>
    {/if}
  </div>

  <div class="set-row" data-set="index">
    <!-- aria-live so a screen-reader user hears the index progress / completion / failure
         without re-navigating; the failure cases also assert role="alert". -->
    <div class="set-what" aria-live="polite">
      <span class="set-name">{indexed ? 'Re-index this folder' : 'Index this folder'}</span>
      {#if ingestRun.status?.state === 'running'}
        <p class="set-hint">
          Indexing <span class="set-path">{ingestRun.status.source_dir}</span>. This can take a while
          for large folders. You can close Settings: indexing keeps running.
        </p>
      {:else if ingest?.state === 'done'}
        <p class="set-ok"><Icon name="check" size={14} /> {ingest.message}</p>
      {:else if ingest?.state === 'stopped'}
        <p class="set-hint">Stopped: {ingest.message}. What finished is in your library.</p>
      {:else if ingest?.state === 'error'}
        <p class="set-err" role="alert">Indexing failed: {ingest.message}</p>
      {:else}
        <p class="set-hint">
          {indexed
            ? 'Reads the folder again. You see what would be indexed before it starts.'
            : 'Reads every supported file in the folder into your library.'}
        </p>
      {/if}
      {#if ingestRun.lostContact}
        <p class="set-err" role="alert">Lost contact with the indexer. It may still be running.</p>
      {/if}
      {#if actionError}<p class="set-err" role="alert">{actionError}</p>{/if}
    </div>
    <div class="set-control">
      <!-- ROADMAP 31: every file's status, Pause and Stop. Closes Settings first, so one overlay
           is open at a time and Escape closes the one in front. -->
      {#if ingestRun.status?.counts}
        <button class="btn" type="button" onclick={viewIndexing} use:tooltip={'Open the indexing screen: every file’s status, Pause and Stop'}>
          View indexing
        </button>
      {/if}
      <button
        class="btn btn-primary"
        type="button"
        onclick={onIndex}
        disabled={busy || dir.trim() === ''}
        use:tooltip={dir.trim() === '' ? 'Choose a folder first' : indexed ? 'Read the folder again; you see what would be indexed before it starts' : 'Read every supported file in this folder into your library'}
      >
        {busy ? 'Indexing…' : indexed ? 'Re-index' : 'Index folder'}
      </button>
    </div>
  </div>
</div>

<h4 class="set-head">Manage files</h4>
<div class="set-box">
  <div class="set-row stack" data-set="files">
    <p class="set-hint first">
      Each file's status. Exclude the ones you don't want, or index just a selection: an excluded
      file is skipped when the whole folder is indexed, and still indexed when you select it here.
    </p>
    <ManageFiles />
  </div>
</div>

<SpacingIgnoreList />

<style>
  .srcrow {
    display: flex;
    gap: 0.5rem;
    align-items: center;
    margin-top: 0.5rem;
  }
  .browse {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    white-space: nowrap;
  }
  .first {
    margin: 0 0 0.6rem;
  }
</style>
