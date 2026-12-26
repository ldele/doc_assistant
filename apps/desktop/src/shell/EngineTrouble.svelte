<script lang="ts">
  // The window for when no engine answers (ADR-062, choices 1, 5 and 6): what happened, the
  // engine's last lines, and what a person can do without an engine. Everything here is the
  // shell's: nothing asks the engine. Closing it leaves the app as it was last time, with
  // Settings open to the theme, the library choice and the update check.
  import {
    appVersion,
    endPortHolder,
    openLogFolder,
    openReleasePage,
    pickPaths,
    restartEngine,
    shellUpdateCheck,
    switchLibrary,
    type EngineState,
  } from '../lib/core/tauri'
  import type { UpdateStatus } from '../lib/core/types'
  import { folderAbove } from '../lib/settings/library'
  import { RELEASES_PAGE, describeUpdate } from '../lib/settings/updates'
  import { ACTION_LABELS, troubleDetails, type EngineAction, type EngineTrouble } from '../lib/shell/engine'
  import { tooltip } from '../lib/shell/tooltip'
  import Dialog from './Dialog.svelte'

  let {
    engine,
    trouble,
    onClose,
  }: { engine: EngineState; trouble: EngineTrouble; onClose: () => void } = $props()

  let busy = $state(false)
  let error = $state<string | null>(null)
  let copied = $state(false)
  let checking = $state(false)
  let update = $state<UpdateStatus | null>(null)
  let version = $state<string | null>(null)
  void appVersion().then((v) => (version = v))
  const line = $derived(update ? describeUpdate(update) : null)

  const ACTS: Record<EngineAction, () => Promise<void>> = {
    'end-holder': () => endPortHolder().then(reload),
    retry: () => restartEngine().then(reload),
    'look-again': () => restartEngine().then(reload),
    'choose-library': chooseLibrary,
    'own-library': () => switchLibrary(null),
  }

  function reload(): void {
    window.location.reload()
  }

  async function chooseLibrary(): Promise<void> {
    const picked = await pickPaths({
      directory: true,
      multiple: false,
      title: 'Choose a library folder (the one holding library.db)',
      startIn: folderAbove(engine.library),
    })
    if (picked?.[0]) await switchLibrary(picked[0])
  }

  async function run(what: () => Promise<unknown>): Promise<void> {
    busy = true
    error = null
    try {
      await what()
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    } finally {
      busy = false
    }
  }

  async function checkForUpdates(): Promise<void> {
    checking = true
    await run(async () => {
      const u = await shellUpdateCheck()
      update = u && { ...u, auto_check_enabled: false }
    })
    checking = false
  }

  async function copyDetails(): Promise<void> {
    await navigator.clipboard.writeText(troubleDetails(engine, trouble.sentence, version))
    copied = true
  }
</script>

<Dialog role="alertdialog" labelledby="engine-title" describedby="engine-what" width="40rem" {onClose}>
  <h2 class="dialog-title" id="engine-title">{trouble.title}</h2>
  <p class="what" id="engine-what">{trouble.sentence}</p>
  {#if engine.library && engine.state !== 'library_missing'}
    <p class="what">Library: <span class="set-path">{engine.library}</span></p>
  {/if}
  {#if error}<p class="set-err" role="alert">{error}</p>{/if}
  <div class="row">
    {#each trouble.actions as a, i (a)}
      <button class="btn" class:btn-primary={i === 0} type="button" disabled={busy} onclick={() => void run(ACTS[a])} use:tooltip={ACTION_LABELS[a].hint}>
        {ACTION_LABELS[a].label}
      </button>
    {/each}
  </div>
  {#if engine.log.length > 0}
    <!-- svelte-ignore a11y_no_noninteractive_tabindex (a scrolling region needs the keyboard) -->
    <pre class="log" tabindex="0" aria-label="The engine's last lines">{engine.log.join('\n')}</pre>
  {/if}
  <p class="what" aria-live="polite">
    {#if line}{line.headline}. {line.detail}{:else}Provenote {version ?? ''}{/if}
  </p>
  <div class="row">
    <button class="btn" type="button" disabled={busy} onclick={() => void checkForUpdates()} use:tooltip={'Ask GitHub whether a newer version exists'}>
      {checking ? 'Checking…' : 'Check for updates'}
    </button>
    <button class="btn" type="button" onclick={() => void run(() => openReleasePage(update?.release_url || RELEASES_PAGE))} use:tooltip={'Open the page with every version in your browser'}>Releases page</button>
    <button class="btn" type="button" onclick={() => void run(openLogFolder)} use:tooltip={"Show the engine's log in the file manager"}>Open the log folder</button>
    <button class="btn" type="button" onclick={() => void run(copyDetails)} use:tooltip={'Copy this message, the version and the last lines'}>{copied ? 'Copied' : 'Copy details'}</button>
  </div>
  <div class="dialog-actions">
    <button class="btn" type="button" onclick={onClose} use:tooltip={'Close this and look around; Settings still opens'}>Close</button>
  </div>
</Dialog>

<style>
  .what {
    margin: 0;
    font-size: var(--text-md);
    line-height: 1.55;
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
  }
  .log {
    margin: 0;
    max-height: 11rem;
    overflow: auto;
    padding: var(--space-2) var(--space-3);
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
    color: var(--fg-2);
    font-size: var(--text-xs);
    line-height: 1.5;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
</style>
