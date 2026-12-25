<script lang="ts">
  // Keyboard-shortcuts help, opened from the toolbar app menu (☰). Read-only reference; the scrim +
  // centered card + Esc-to-close shell matches ConfirmDialog / the other hand-rolled modals.
  import Icon from './Icon.svelte'
  import Dialog from './Dialog.svelte'
  import { MOD_KEY } from '../lib/shell/keys'
  import { tooltip } from '../lib/shell/tooltip'

  let { onClose }: { onClose: () => void } = $props()

  const mod = MOD_KEY

  const rows: { keys: string[]; label: string }[] = [
    { keys: [mod, 'K'], label: 'Open search (chats + documents)' },
    { keys: [mod, ','], label: 'Open or close Settings' },
    { keys: [mod, '1'], label: 'Go to Chat, ready to ask' },
    { keys: [mod, '2'], label: 'Go to Library' },
    { keys: [mod, '3'], label: 'Go to Graph' },
    { keys: [mod, 'N'], label: 'Start a new chat' },
    { keys: ['Alt', '←'], label: 'Go back to the screen before' },
    { keys: ['Alt', '→'], label: 'Go forward again' },
    { keys: [mod, 'F'], label: 'Search the open paper and the Library' },
    { keys: ['Esc'], label: 'Leave a document, back to the list' },
    { keys: [mod, '+'], label: 'Zoom in' },
    { keys: [mod, '-'], label: 'Zoom out' },
    { keys: [mod, '0'], label: 'Zoom back to 100 %' },
    { keys: ['←', '→', '↑', '↓'], label: 'Move between documents in the Library' },
    { keys: ['Enter'], label: 'Send message (in the chat composer)' },
    { keys: ['Shift', 'Enter'], label: 'New line in the composer' },
    { keys: ['Esc'], label: 'Close a dialog, menu, or the search overlay' },
  ]
</script>

<Dialog label="Keyboard shortcuts" width="30rem" gap="var(--space-3)" {onClose}>
  <div class="dialog-head">
    <h2><Icon name="keyboard" size={18} /> Keyboard shortcuts</h2>
    <button class="iconbtn" onclick={onClose} aria-label="Close" type="button" use:tooltip={'Close the shortcuts list'}>
      <Icon name="x" size={16} />
    </button>
  </div>
  <ul class="rows">
    {#each rows as r (r.label)}
      <li>
        <span class="keys">
          {#each r.keys as k (k)}<kbd>{k}</kbd>{/each}
        </span>
        <span class="label">{r.label}</span>
      </li>
    {/each}
  </ul>
</Dialog>

<style>
  h2 {
    margin: 0;
    font-size: var(--text-title);
    font-family: var(--font-serif);
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
  }
  .iconbtn {
    display: inline-flex;
    padding: 0.2rem;
    border: none;
    background: none;
    color: var(--fg-2);
    border-radius: 6px;
    cursor: pointer;
  }
  .iconbtn:hover {
    color: var(--fg);
    background: var(--surface-2);
  }
  .rows {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
  }
  .rows li {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: 0.4rem 0.2rem;
  }
  .keys {
    flex: none;
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    min-width: 6.5rem;
  }
  kbd {
    font: inherit;
    font-size: var(--text-xs);
    line-height: 1;
    padding: 0.2rem 0.4rem;
    border: 1px solid var(--border);
    border-bottom-width: 2px;
    border-radius: 5px;
    background: var(--surface-2);
    color: var(--fg);
  }
  .label {
    font-size: var(--text-md);
    color: var(--fg-2);
  }
</style>
