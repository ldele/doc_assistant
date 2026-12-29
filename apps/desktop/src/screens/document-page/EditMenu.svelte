<script lang="ts">
  // The *Edit* menu of one section of a document (docs/wireframes/document-page-edit-and-sidebar.md,
  // the owner's choice of 2026-12-29): at the right of the section's heading, the same on each, and
  // the way in to every correction of it. A new correction is a line here, not a button on the page.
  import { menuKeys } from '../../lib/shell/menu'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  let {
    section,
    items,
  }: {
    /** The section's name, as its heading says it. */
    section: string
    /** `off`: greyed, and then `tip` says why. */
    items: { label: string; tip: string; run: () => void; off: boolean }[]
  } = $props()

  let open = $state(false)
  let box = $state<HTMLElement>()
</script>

<svelte:window onpointerdown={(e) => { if (open && !(e.target instanceof Node && box?.contains(e.target))) open = false }} />

<div class="edit" bind:this={box}>
  <button
    class="btn"
    type="button"
    aria-haspopup="menu"
    aria-expanded={open}
    aria-label={`Edit ${section}`}
    onclick={() => (open = !open)}
    use:tooltip={open ? 'Close this menu' : 'Show what can be corrected in this section'}
  >
    Edit <Icon name="chevron-down" size={13} />
  </button>
  {#if open}
    <div class="editmenu" role="menu" aria-label={`Edit ${section}`} tabindex="-1" use:menuKeys={() => (open = false)}>
      {#each items as item (item.label)}
        <button
          class="editrow"
          role="menuitem"
          type="button"
          disabled={item.off}
          onclick={() => {
            open = false
            item.run()
          }}
          use:tooltip={item.tip}
        >{item.label}</button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .edit {
    position: relative;
    flex: none;
    margin-left: auto;
  }
  .editmenu {
    position: absolute;
    z-index: 30;
    top: calc(100% + 4px);
    right: 0;
    min-width: 13rem;
    padding: var(--space-1);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    box-shadow: var(--shadow-2);
  }
  .editrow {
    display: block;
    width: 100%;
    min-height: 30px;
    padding: var(--space-1) var(--space-2);
    border: none;
    border-radius: 6px;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-md);
    font-weight: 400;
    text-align: left;
    white-space: nowrap;
    cursor: pointer;
  }
  .editrow:hover:not(:disabled) {
    background: var(--surface-2);
  }
  .editrow:disabled {
    opacity: 0.5;
    cursor: default;
  }
</style>
