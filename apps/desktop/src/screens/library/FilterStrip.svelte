<script lang="ts">
  // The strip above the Library grid (docs/specs/feature-keyword-filter-overlay.md): the keyword
  // filter, and *Metadata to check* with how many papers have a missing or doubtful detail.
  // The always-visible residue of the keyword filter: a "Filter by keyword" trigger that opens the
  // two-pane overlay, plus the currently-*selected* keywords as removable chips (the "selected on top"
  // idea). Dumb by design — App owns the selection; this renders + emits open/remove/clear.
  import Icon from '../../shell/Icon.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    selected,
    resultCount,
    hasKeywords,
    toCheck,
    onOpenToCheck,
    onOpen,
    onRemove,
    onClear,
  }: {
    selected: string[]
    resultCount: number
    hasKeywords: boolean // the corpus has keywords to filter by (else its part is left out)
    /** Papers whose metadata is to check here; 0 shows nothing. */
    toCheck: number
    onOpenToCheck: () => void
    onOpen: () => void
    onRemove: (value: string) => void
    onClear: () => void
  } = $props()
</script>

{#if hasKeywords || toCheck > 0}
  <div class="strip">
    {#if toCheck > 0}
      <button class="trigger check" onclick={onOpenToCheck} type="button" use:tooltip={'List the papers whose title, authors or year is missing or looks wrong, to correct them'}>
        <Icon name="triangle-alert" size={13} />
        Metadata to check · {toCheck.toLocaleString('en-US')}
      </button>
    {/if}
    {#if hasKeywords}
    <button class="trigger" class:on={selected.length > 0} onclick={onOpen} type="button" use:tooltip={selected.length === 0 ? 'Show only the documents with keywords you pick' : 'Change which keywords filter the documents'}>
      <Icon name="tag" size={13} />
      {selected.length === 0 ? 'Filter by keyword…' : `Keywords · ${selected.length}`}
    </button>
    {#if selected.length > 0}
      <div class="chips" role="group" aria-label="Selected keyword filters">
        {#each selected as k (k)}
          <button
            class="chip"
            type="button"
            use:tooltip={`Stop filtering by “${k}”`}
            aria-label="Remove {k} filter"
            onclick={() => onRemove(k)}
          >
            <span class="chiptext">{k}</span>
            <Icon name="x" size={11} />
          </button>
        {/each}
      </div>
      <span class="count">{resultCount.toLocaleString('en-US')} doc{resultCount === 1 ? '' : 's'}</span>
      <button class="clear" onclick={onClear} type="button" use:tooltip={'Stop filtering by keyword and show every document'}>Clear</button>
    {/if}
    {/if}
  </div>
{/if}

<style>
  .strip {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.4rem 0.55rem;
    padding: var(--space-2) 0;
    border-bottom: 1px solid var(--border);
  }
  .trigger {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font: inherit;
    font-size: var(--text-meta);
    cursor: pointer;
    color: var(--fg-2);
    background: var(--surface);
    border: 1px solid var(--control-border);
    border-radius: 999px;
    padding: 0.2rem 0.6rem;
    flex: none;
  }
  .trigger:hover {
    color: var(--fg);
    border-color: var(--accent);
  }
  .trigger.check {
    color: var(--warn-fg);
  }
  .trigger.on {
    color: var(--accent);
    border-color: var(--accent);
    font-weight: 600;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    min-width: 0;
  }
  /* Selected keyword — filled accent + ✕, clicking removes it (the overlay is where you add more). */
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font: inherit;
    font-size: var(--text-xs);
    font-weight: 600;
    cursor: pointer;
    color: var(--accent-fg);
    background: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 0.12rem 0.42rem;
    max-width: 100%;
    min-width: 0;
  }
  .chip:hover {
    filter: brightness(1.05);
  }
  .chiptext {
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .count {
    font-size: var(--text-xs);
    color: var(--fg-2);
    font-variant-numeric: tabular-nums;
    flex: none;
  }
  .clear {
    font: inherit;
    font-size: var(--text-xs);
    cursor: pointer;
    background: none;
    border: none;
    color: var(--fg-2);
    padding: 0.1rem 0.2rem;
    border-radius: 6px;
    flex: none;
  }
  .clear:hover {
    color: var(--fg);
  }
</style>
