<script lang="ts">
  // *Make a folder* (ADR-080): the paper and the papers similar to it, each of which can be
  // unticked, in a folder the person names. An ordinary folder afterwards: it does not follow the
  // list. A name that is taken adds to that folder, and the window says so first.
  import { onMount, untrack } from 'svelte'
  import { library } from '../../lib/library/documents.svelte'
  import { folders, makeFolderOf } from '../../lib/library/folders.svelte'
  import { docLabel, folderNamed } from '../../lib/library/library'
  import { tooltip } from '../../lib/shell/tooltip'
  import Dialog from '../../shell/Dialog.svelte'

  const ids = untrack(() => folders.makeOf ?? [])
  const offered = ids.flatMap((id) => library.list.find((d) => d.id === id) ?? [])
  let ticked = $state<Set<string>>(new Set(offered.map((d) => d.id)))
  let name = $state('')
  let busy = $state(false)
  let error = $state<string | null>(null)
  let box = $state<HTMLInputElement | null>(null)

  const taken = $derived(folderNamed(folders.list, name))
  const ready = $derived(name.trim() !== '' && ticked.size > 0 && !busy)

  onMount(() => box?.focus())

  function toggle(id: string): void {
    const next = new Set(ticked)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    ticked = next
  }

  function close(): void {
    folders.makeOf = null
  }

  async function make(): Promise<void> {
    if (!ready) return
    busy = true
    error = null
    try {
      await makeFolderOf(name.trim(), offered.filter((d) => ticked.has(d.id)).map((d) => d.id))
    } catch (e) {
      error = `The folder is not complete: ${e instanceof Error ? e.message : String(e)}`
      busy = false
    }
  }
</script>

<Dialog label="Make a folder" width="31rem" onClose={close}>
  <h2 class="dialog-title">Make a folder</h2>
  <label class="name">
    <span>Name</span>
    <input
      type="text"
      bind:this={box}
      bind:value={name}
      placeholder="Folder name"
      onkeydown={(e) => e.key === 'Enter' && void make()}
    />
  </label>
  <fieldset>
    <legend>Documents ({ticked.size.toLocaleString('en-US')})</legend>
    <div class="docs">
      {#each offered as d (d.id)}
        <label class="doc">
          <input type="checkbox" checked={ticked.has(d.id)} onchange={() => toggle(d.id)} />
          <span>{docLabel(d)}</span>
        </label>
      {/each}
    </div>
  </fieldset>
  <p class="small-hint">
    {#if taken}
      You already have a folder named “{taken.name}”. They are added to it.
    {:else}
      A document can be in several folders, and nothing is moved on your disk.
    {/if}
  </p>
  {#if error}<p class="small-err" role="alert">{error}</p>{/if}
  <div class="dialog-actions">
    <button class="btn" type="button" onclick={close} use:tooltip={'Close without making a folder'}>Cancel</button>
    <button
      class="btn btn-primary"
      type="button"
      disabled={!ready}
      onclick={() => void make()}
      use:tooltip={taken ? 'Add the ticked documents to that folder' : 'Make this folder with the ticked documents in it'}
    >
      {busy ? 'Saving…' : taken ? 'Add to the folder' : 'Make the folder'}
    </button>
  </div>
</Dialog>

<style>
  .name {
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  .name span,
  legend {
    font-size: var(--text-sm);
    color: var(--fg-2);
    padding: 0;
  }
  .name input {
    font: inherit;
    color: var(--fg);
    background: var(--bg);
    border: 1px solid var(--field-border);
    border-radius: 8px;
    padding: 0.4rem 0.6rem;
  }
  fieldset {
    border: none;
    margin: 0;
    padding: 0;
    min-width: 0;
  }
  .docs {
    max-height: 40vh;
    overflow-y: auto;
    margin-top: var(--space-1);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.25rem;
  }
  .doc {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    padding: 0.3rem 0.4rem;
    border-radius: 6px;
    cursor: pointer;
  }
  .doc:hover {
    background: var(--surface);
  }
  .doc span {
    min-width: 0;
    overflow-wrap: anywhere;
  }
</style>
