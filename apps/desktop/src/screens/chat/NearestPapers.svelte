<script lang="ts">
  // One plain line above an answer the library does not seem to cover, and the papers that came
  // nearest, each opening in the Library. The answer is written below it all the same.
  import type { FoundDocument } from '../../lib/core/types'
  import { nearestLine, nearestRows } from '../../lib/chat/nearest'
  import { library } from '../../lib/library/documents.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    documents,
    scoped,
    onOpenRecord = undefined,
  }: {
    documents: FoundDocument[]
    scoped: boolean
    onOpenRecord?: (kind: 'document' | 'folder' | 'concept', id: string) => void
  } = $props()
  const rows = $derived(nearestRows(documents, library.list))
</script>

<section class="nearest" aria-label="Nearest papers">
  <p>{nearestLine(scoped)}</p>
  {#if rows.length > 0}
    <span class="muted">Nearest:</span>
    <ul>
      {#each rows as r (r.key)}
        {@const id = r.id}
        <li>
          {#if id !== null && onOpenRecord}
            <button type="button" onclick={() => onOpenRecord('document', id)} use:tooltip={`Open “${r.label}” in the Library`}>{r.label}</button>
          {:else}{r.label}{/if}
        </li>
      {/each}
    </ul>
  {/if}
</section>

<style>
  .nearest {
    margin-bottom: var(--space-3);
    max-width: 48rem;
    font-size: var(--text-sm);
  }
  .nearest > p {
    margin: 0 0 var(--space-1);
    font-weight: 600;
  }
  .nearest ul {
    margin: 0;
    padding-left: 1.1rem;
  }
  .nearest button {
    padding: 0.1rem 0;
    border: none;
    background: none;
    color: var(--accent);
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .nearest button:hover {
    text-decoration: underline;
  }
</style>
