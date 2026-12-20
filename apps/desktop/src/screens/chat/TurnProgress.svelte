<script lang="ts">
  // What is happening while an answer is prepared: one line, and under it the documents the search
  // found, so there is something to read before the first word. The words and the rows are
  // `lib/chat/steps.ts`'s (tested); documents are named as the Library names them.
  import type { TurnStep } from '../../lib/core/types'
  import { foundRows, stepLine } from '../../lib/chat/steps'
  import { library } from '../../lib/library/documents.svelte'
  import Icon from '../../shell/Icon.svelte'

  let { step }: { step: TurnStep | null } = $props()
  const rows = $derived(foundRows(step, library.list))
</script>

<p class="step" role="status">
  <span class="spinner" aria-hidden="true"></span>
  {stepLine(step, library.list.length)}
</p>
{#if rows.length > 0}
  <ul class="found" aria-label="Documents found">
    {#each rows as r (r.key)}
      <li>
        <Icon name="file-text" size={13} />
        <span class="name">{r.label}</span>
        <span class="muted">{r.passages}</span>
      </li>
    {/each}
  </ul>
{/if}

<style>
  .step {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin: 0;
    color: var(--fg-2);
    font-size: var(--text-sm);
  }
  .found {
    list-style: none;
    margin: var(--space-2) 0 0;
    padding: 0;
    display: grid;
    gap: var(--space-1);
    font-size: var(--text-sm);
  }
  .found li {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
  }
  .found li > :global(svg) {
    flex: none;
    color: var(--fg-2);
  }
  .name {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .muted {
    flex: none;
  }
</style>
