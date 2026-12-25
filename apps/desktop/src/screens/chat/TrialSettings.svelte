<script lang="ts">
  // The line above the question box while *Settings › Retrieval* has trial settings on: what they are,
  // a comparison with the defaults, and the way back. Without it a chat ran on changed settings with
  // nothing on screen saying so. The words are lib/chat/trial.ts's (tested).
  import { chat } from '../../lib/chat/chat.svelte'
  import { changesSearch, trialParts } from '../../lib/chat/trial'
  import { tooltip } from '../../lib/shell/tooltip'

  interface Props {
    onCompare: () => void
    onReset: () => void
  }
  let { onCompare, onReset }: Props = $props()

  const parts = $derived(trialParts(chat.overrides))
  const noQuestion = $derived(chat.input.trim() === '')
</script>

{#if parts.length > 0}
  <section class="trial" aria-label="Trial settings">
    <p class="muted">
      <strong>Trial settings:</strong> {parts.join(' · ')}. Until you restart.
      {#if chat.compareFailed}<span class="failed" role="alert">The comparison did not work. Try it again.</span>{/if}
    </p>
    {#if changesSearch(chat.overrides)}
      <button
        class="btn"
        type="button"
        onclick={onCompare}
        disabled={chat.sending || chat.comparing || noQuestion}
        use:tooltip={noQuestion ? 'Type a question first' : 'See which passages your settings find for this question, beside the defaults. No answer is written'}
      >{chat.comparing ? 'Comparing…' : 'Compare with defaults'}</button>
    {/if}
    <button class="btn btn-quiet" type="button" onclick={onReset} use:tooltip={'Drop your trial settings and use the defaults again'}>Back to defaults</button>
  </section>
{/if}

<style>
  .trial {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    padding: var(--space-2) 0;
    font-size: var(--text-sm);
  }
  p {
    flex: 1 1 16rem;
    min-width: 0;
    margin: 0;
  }
  .failed {
    color: var(--warn-fg);
  }
</style>
