<script lang="ts">
  // One line that opens something in the Library: a document, or a passage of one. Without
  // `onOpen` it is the same line and no button (a document that is no longer there).
  import Icon from './Icon.svelte'
  import { tooltip } from '../lib/shell/tooltip'

  let {
    text,
    tip,
    passage = false,
    onOpen = null,
  }: {
    text: string
    tip: string
    /** A passage of the document above it: set in, quieter, with no icon. */
    passage?: boolean
    onOpen?: (() => void) | null
  } = $props()
</script>

{#if onOpen}
  <button class="door" class:passage type="button" onclick={onOpen} use:tooltip={tip}>
    {#if !passage}<Icon name="file-text" size={13} />{/if}
    <span>{text}</span>
  </button>
{:else}
  <p class="door gone" class:passage>
    {#if !passage}<Icon name="file-text" size={13} />{/if}
    <span>{text}</span>
  </p>
{/if}

<style>
  .door {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    max-width: 100%;
    min-height: 1.6rem;
    margin: 0;
    padding: 0 var(--space-1);
    border: none;
    border-radius: 6px;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-sm);
    text-align: left;
    cursor: pointer;
  }
  .door > span {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .door > :global(svg) {
    flex: none;
    color: var(--fg-2);
  }
  .door.passage {
    margin-left: 1.3rem;
    max-width: calc(100% - 1.3rem);
    color: var(--fg-2);
  }
  .door:not(.gone):hover {
    background: var(--surface-2);
    color: var(--accent);
  }
  .door.gone {
    cursor: default;
    color: var(--fg-2);
  }
</style>
