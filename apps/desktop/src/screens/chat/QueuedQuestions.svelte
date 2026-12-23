<script lang="ts">
  // The questions sent while an answer is written, above the question box: when they go, and for
  // each a way back into the box or out of the line. The rules are lib/chat/queue.ts's (tested).
  import { chat } from '../../lib/chat/chat.svelte'
  import { queueNote } from '../../lib/chat/queue'
  import { shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  interface Props {
    onEdit: (id: number) => void
    onRemove: (id: number) => void
    onSendNow: () => void
  }
  let { onEdit, onRemove, onSendNow }: Props = $props()

  const at = $derived({ status: shell.status, sending: chat.sending, paused: chat.paused })
  const boxFull = $derived(chat.input.trim() !== '')
</script>

{#if chat.queue.length > 0}
  <section class="queue" aria-label="Queued questions">
    <div class="head">
      <p class="muted" role="status"><strong>Queued.</strong> {queueNote(chat.queue.length, at)}</p>
      {#if at.paused && !at.sending && at.status === 'ready'}
        <button class="btn" type="button" onclick={onSendNow} use:tooltip={'Ask the first queued question now'}>Send now</button>
      {/if}
    </div>
    <ul>
      {#each chat.queue as q (q.id)}
        <li>
          <span class="text" title={q.text}>{q.text}</span>
          <button class="btn btn-quiet btn-icon" type="button" disabled={boxFull} onclick={() => onEdit(q.id)} aria-label="Edit this queued question" use:tooltip={boxFull ? 'Send or clear the question in the box first' : 'Put it back in the box to change it'}><Icon name="pencil" size={14} /></button>
          <button class="btn btn-quiet btn-icon" type="button" onclick={() => onRemove(q.id)} aria-label="Remove this queued question" use:tooltip={'Take it out of the queue; it is not asked'}><Icon name="x" size={14} /></button>
        </li>
      {/each}
    </ul>
  </section>
{/if}

<style>
  .queue {
    padding: var(--space-2) 0;
    font-size: var(--text-sm);
  }
  .head {
    display: flex;
    align-items: center;
    gap: var(--space-3);
  }
  p {
    margin: 0;
  }
  strong {
    color: var(--fg);
  }
  ul {
    list-style: none;
    margin: var(--space-1) 0 0;
    padding: 0;
    display: grid;
    gap: var(--space-1);
    /* A long line scrolls here, so it never pushes the answer off the screen. */
    max-height: 7.5rem;
    overflow-y: auto;
  }
  li {
    display: flex;
    align-items: center;
    gap: var(--space-1);
    min-width: 0;
    padding: var(--space-1) var(--space-1) var(--space-1) var(--space-3);
    border-radius: 8px;
    background: var(--surface-2);
  }
  .text {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
</style>
