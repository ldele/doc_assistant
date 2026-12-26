<script lang="ts">
  // The start screen New chat opens (A8a, `[s2]`): the question first, with sample questions that
  // follow the mode. The mode and *Search in* sit on the question box (`StartOptions.svelte`,
  // interface review item 11, docs/wireframes/start-screen.md); while setup is unfinished the chat
  // pane shows its setup card instead of this screen.
  import Icon from '../../shell/Icon.svelte'
  import { sampleQuestionsFor } from '../../lib/chat/setup'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    modeId,
    onUseSample,
  }: {
    modeId: string
    onUseSample: (q: string) => void
  } = $props()

  const samples = $derived(sampleQuestionsFor(modeId))
</script>

<div class="start">
  <span class="state-mark"><Icon name="book-open-text" size={26} /></span>
  <h2>Ask your library a question</h2>
  <p class="sub">
    Every answer is grounded in your own documents, with inline citations, provenance, and
    per-claim review.
  </p>

  <div class="samples">
    {#each samples as q (q)}
      <button class="sample" onclick={() => onUseSample(q)} type="button" use:tooltip={'Put this question in the box, ready to edit or send'}>{q}</button>
    {/each}
  </div>
</div>

<style>
  .start {
    max-width: 560px;
    margin: var(--space-6) auto 0;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: var(--space-2);
  }
  .state-mark {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: var(--surface-2);
    color: var(--accent);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: var(--space-2);
  }
  h2 {
    font-family: var(--font-serif);
    font-size: var(--text-title);
    font-weight: 600;
    color: var(--fg);
    margin: 0;
  }
  .sub {
    color: var(--fg-2);
    font-size: var(--text-sm);
    line-height: 1.6;
    max-width: 46ch;
    margin: 0 0 var(--space-2);
  }
  .samples {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    margin-top: var(--space-3);
    width: min(100%, 22rem);
  }
  /* A suggested question, not an action: it fills the composer and sends nothing. */
  .sample {
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    color: var(--accent);
    background: var(--surface);
    border: 1px solid var(--control-border);
    border-radius: 999px;
    padding: var(--space-2) var(--space-3);
  }
  .sample:hover {
    border-color: var(--accent);
  }
</style>
