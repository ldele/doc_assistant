<script lang="ts">
  // The metadata of the open document (the owner, 2026-12-29): what the app will show and cite for
  // it, one line a field, with a mark on what is missing or does not read right, and the one button
  // that corrects it. The marks are the server's (`library.needs_a_look`), the same ones the
  // Library's *Metadata to check* lists; *It's fine* on one is kept in both. The title is on the page
  // above, so it has a line only when it is marked. The DOI is read from the document and cannot be
  // written here, so a missing one is said and not marked.
  import type { LibraryDocument } from '../../lib/core/types'
  import { metadataRows } from '../../lib/library/documentpage'
  import { openEditMetadata } from '../../lib/library/documents.svelte'
  import { checksOf, sayFine } from '../../lib/library/needsALook.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let { doc }: { doc: LibraryDocument } = $props()

  const checks = $derived(checksOf(doc.id))
  const rows = $derived(metadataRows(doc, checks))
</script>

<section class="metadata" aria-labelledby="metadata-h">
  <div class="top">
    <h3 id="metadata-h">Metadata</h3>
    {#if checks.length > 0}<span class="tocheck">{checks.length} to check</span>{/if}
    <button class="btn" type="button" onclick={() => openEditMetadata(doc.id)} use:tooltip={'Write the title, authors or year yourself; a re-run keeps what you write'}>Edit metadata…</button>
  </div>
  <dl>
    {#each rows as row (row.name)}
      <dt class="muted">{row.name}</dt>
      <dd>
        <span class={row.check?.missing ? 'tocheck' : row.none ? 'muted' : 'value'} use:tooltip={row.full}>{row.value}</span>
        {#if row.check}
          {@const check = row.check}
          {#if !check.missing}<span class="tocheck">{check.label}</span>{/if}
          <button class="btn btn-quiet" type="button" onclick={() => void sayFine(doc.id, check, true)} use:tooltip={'It is right as it is: do not mark it again'}>It’s fine</button>
        {:else if row.yours}
          <span class="muted yours">written by you</span>
        {/if}
      </dd>
    {/each}
  </dl>
</section>

<style>
  .metadata {
    max-width: 52rem;
    margin-top: var(--space-3);
    padding: 0.6rem 0.85rem;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }
  .top .btn {
    margin-left: auto;
  }
  h3 {
    margin: 0;
    font-size: var(--text-md);
  }
  dl {
    display: grid;
    align-items: baseline;
    grid-template-columns: 4.5rem minmax(0, 1fr);
    gap: 0.25rem var(--space-3);
    margin: 0.4rem 0 0;
    font-size: var(--text-sm);
    line-height: 1.5;
  }
  dd {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.1rem 0.5rem;
    margin: 0;
  }
  .value {
    overflow-wrap: anywhere;
  }
  .yours {
    font-size: var(--text-xs);
  }
</style>
