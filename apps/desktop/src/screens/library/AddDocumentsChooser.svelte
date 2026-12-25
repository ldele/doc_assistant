<script lang="ts">
  // AD1 entry — the step between "Add documents" and files being staged.
  //
  // **Why it exists.** The button used to call the OS picker directly, so the app jumped straight
  // to Explorer. That hid the other half of AD1: the window has always accepted a dropped file,
  // but nothing on screen ever said so unless you were already mid-drag. This dialog names both
  // routes in one place, which is also the only way a first-time user learns the drop exists.
  //
  // **The drop target is still the whole window, not this box.** Tauri intercepts the OS drag
  // before the DOM sees it (`tauri://drag-drop`), so a DOM drop handler here would never fire.
  // The zone is therefore an *aiming point and a label*, and it highlights from `accept.dragging`
  // — the same window-level signal that drives App's full-window veil. Dropping anywhere works;
  // this simply tells you that.
  //
  // Once anything is staged, `stagePaths` closes this dialog and the review sheet (AD2) takes over.

  import Icon from '../../shell/Icon.svelte'
  import Dialog from '../../shell/Dialog.svelte'
  import { scanZoteroLibrary } from '../../lib/core/api'
  import { pickPaths } from '../../lib/core/tauri'
  import type { CatalogueScan } from '../../lib/core/types'
  import { accept, closeChooser, pickDocuments, stagePaths } from '../../lib/library/accept.svelte'
  import { formatLine, limitLine } from '../../lib/library/formats'
  import { linkedQuestion, nothingToAdd } from '../../lib/library/catalogue'
  import { linkedFolder, rememberLinkedFolder } from '../../lib/library/prefs.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  /** Mirrors the server-side format list in words; the verdicts themselves come from AD2. */

  // --- Import from Zotero (ROADMAP 17) --------------------------------------------------------
  //
  // A third *route to paths*, not a third add path. The scan hands back absolute paths and this
  // stages them, so the review sheet, the duplicate check and the copy-or-reference choice are
  // the ones the user already knows — and re-importing a library they have already imported is
  // simply an add where everything reads as a duplicate.
  //
  // The default folder is tried first because it is right for almost everyone; the folder picker
  // only appears once that has actually failed, so the common case is one click.
  let zoteroBusy = $state(false)
  let zoteroError = $state<string | null>(null)
  let zoteroNote = $state<string | null>(null)
  let askedForFolder = $state(false)
  // Files Zotero keeps outside its own folder: it stores their place relative to a setting of its
  // own, so the folder has to be given once. Then it is remembered.
  let dataFolder: string | null = null
  let linked = $state<{ question: string; scan: CatalogueScan } | null>(null)

  async function importFromZotero(
    dataDir: string | null = null,
    linkedDir: string | null = linkedFolder(),
  ): Promise<void> {
    if (zoteroBusy) return
    zoteroBusy = true
    zoteroError = null
    zoteroNote = null
    linked = null
    dataFolder = dataDir
    try {
      const scan = await scanZoteroLibrary(dataDir, linkedDir)
      if (linkedDir !== null && scan.linked_found > 0) rememberLinkedFolder(linkedDir)
      const question = linkedQuestion(scan, linkedDir)
      if (question !== null) {
        linked = { question, scan }
        return
      }
      if (scan.paths.length > 0) {
        stageScan(scan)
        return
      }
      // Found the library, staged nothing. Say what was in it rather than "0 documents", which
      // reads as a broken import when the reasons are all perfectly ordinary.
      zoteroNote = nothingToAdd(scan.skipped)
    } catch (e) {
      zoteroError = e instanceof Error ? e.message : String(e)
      askedForFolder = true
    } finally {
      zoteroBusy = false
    }
  }

  /** The catalogue's own folders go along, so a reference-add registers those rather than one per
   *  attachment. The adapter reports them precisely because it knows and we do not. */
  function stageScan(scan: CatalogueScan): void {
    stagePaths(scan.paths, scan.roots)
  }

  async function chooseLinkedFolder(): Promise<void> {
    const chosen = await pickPaths({
      directory: true,
      multiple: false,
      title: 'Choose the folder Zotero links files from',
    })
    if (chosen && chosen.length > 0) await importFromZotero(dataFolder, chosen[0])
  }

  async function chooseZoteroFolder(): Promise<void> {
    const chosen = await pickPaths({
      directory: true,
      multiple: false,
      title: 'Choose your Zotero data folder',
    })
    if (chosen && chosen.length > 0) await importFromZotero(chosen[0])
  }
</script>

<Dialog labelledby="addchooser-title" width="30rem" padding="0.9rem 1rem 1rem" gap="0" onClose={closeChooser}>
  <div class="head">
    <h2 id="addchooser-title">Add documents</h2>
    <button class="x" onclick={closeChooser} aria-label="Close" type="button" use:tooltip={'Close without adding anything'}>
      <Icon name="x" size={16} />
    </button>
  </div>

  <div class="zone" class:over={accept.dragging}>
    <Icon name="file-text" size={26} />
    <strong>{accept.dragging ? 'Drop them now' : 'Drag files or folders here'}</strong>
    {#if accept.accepts}
      <span class="formats">{formatLine(accept.accepts.extensions)}</span>
      <span class="formats">{limitLine(accept.accepts)}</span>
    {/if}
  </div>

  <p class="or"><span>or</span></p>

  <div class="routes">
    <button
      class="route"
      onclick={() => void pickDocuments()}
      disabled={accept.picking}
      type="button"
      use:tooltip={accept.picking ? 'A file picker is already open' : 'Pick files to add; you review them before anything is copied'}
    >
      <Icon name="file-text" size={15} />
      Choose files…
    </button>
    <button
      class="route"
      onclick={() => void pickDocuments({ directory: true })}
      disabled={accept.picking}
      type="button"
      use:tooltip={accept.picking ? 'A file picker is already open' : 'Pick a folder; its documents are listed for review first'}
    >
      <Icon name="folder" size={15} />
      Choose a folder…
    </button>
    <button
      class="route"
      onclick={() => void importFromZotero()}
      disabled={zoteroBusy || accept.picking}
      type="button"
      use:tooltip={'List the files your reference library has attached, for review first'}
    >
      <Icon name="library" size={15} />
      {zoteroBusy ? 'Reading your library…' : 'Import from Zotero…'}
    </button>
  </div>

  {#if zoteroError}
    <!-- Not having Zotero, or keeping it elsewhere, is an ordinary state of the world. The
         server's message is already a sentence written for a person, so it is shown verbatim
         and followed by the one action that can fix it. -->
    <p class="zotero err" role="alert">
      {zoteroError}
      {#if askedForFolder}
        <button class="inline" onclick={() => void chooseZoteroFolder()} type="button" use:tooltip={'Point to the folder where your reference library keeps its data'}>
          Choose the folder…
        </button>
      {/if}
    </p>
  {:else if linked}
    {@const scan = linked.scan}
    <div class="zotero linked" role="status">
      <p>{linked.question}</p>
      <div class="answers">
        <button class="btn" onclick={() => void chooseLinkedFolder()} type="button" use:tooltip={'Point to the folder; it is remembered for the next import'}>
          <Icon name="folder" size={14} /> Choose the folder…
        </button>
        {#if scan.paths.length > 0}
          <button class="btn btn-quiet" onclick={() => stageScan(scan)} type="button" use:tooltip={'Go on to the review with the files that were found'}>
            Go on without {scan.linked === 1 ? 'it' : 'them'}
          </button>
        {/if}
      </div>
    </div>
  {:else if zoteroNote}
    <p class="zotero">{zoteroNote}</p>
  {/if}

  <!-- Said before anything is chosen, because it is the answer to "what is about to happen to my
       files?" — the placement choice itself lives in the review sheet, where it can be changed. -->
  <p class="note">
    Nothing is copied or indexed yet. You will see what would happen to each file, and choose
    whether to copy them or leave them where they are, before anything is applied.
  </p>
</Dialog>

<style>
  .zotero {
    margin: 0.55rem 0 0;
    font-size: var(--text-meta);
    line-height: 1.45;
    color: var(--fg-2);
  }
  .linked p {
    margin: 0;
    overflow-wrap: anywhere; /* a folder's path */
  }
  .answers {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.5rem;
  }
  .zotero.err {
    color: var(--danger);
  }
  .inline {
    font: inherit;
    color: var(--accent);
    background: none;
    border: none;
    padding: 0;
    cursor: pointer;
    text-decoration: underline;
  }
  .head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.7rem;
  }
  h2 {
    margin: 0;
    font-size: var(--text-lg);
    color: var(--fg);
  }
  .x {
    background: none;
    border: none;
    color: var(--fg-2);
    cursor: pointer;
    padding: 0.2rem;
    border-radius: var(--radius-sm);
  }
  .x:hover {
    background: var(--surface-2);
    color: var(--fg);
  }

  .zone {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.35rem;
    padding: 1.5rem 1rem;
    border: 1.5px dashed var(--border);
    border-radius: 10px;
    color: var(--fg-2);
    text-align: center;
    transition: border-color 120ms ease, background 120ms ease;
  }
  .zone.over {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, transparent);
    color: var(--fg);
  }
  .zone strong {
    color: var(--fg);
    font-size: var(--text-lg);
  }
  .formats {
    font-size: var(--text-meta);
  }

  /* A rule with the word sitting on it — the two routes are alternatives, not a sequence. */
  .or {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.8rem 0;
    color: var(--fg-2);
    font-size: var(--text-meta);
  }
  .or::before,
  .or::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  .routes {
    display: flex;
    gap: 0.5rem;
  }
  .route {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--control-border);
    border-radius: var(--radius-sm);
    background: var(--surface-2);
    color: var(--fg);
    font-size: var(--text-md);
    cursor: pointer;
  }
  .route:hover:not(:disabled) {
    border-color: var(--accent);
  }
  .route:disabled {
    opacity: 0.55;
    cursor: default;
  }

  .note {
    margin: 0.8rem 0 0;
    font-size: var(--text-meta);
    color: var(--fg-2);
    line-height: 1.45;
  }

  @media (prefers-reduced-motion: reduce) {
    .zone {
      transition: none;
    }
  }
</style>
