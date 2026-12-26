<script lang="ts">
  // *How this answer was made* (A8b; *Provenance & usage* until then, GLOSSARY U-008): the
  // provenance card, *What the answer carried* and the usage line, folded under the answer.
  import type { TurnResult } from '../../lib/core/types'
  import Markdown from './Markdown.svelte'
  import CarriedCard from './CarriedCard.svelte'

  let { result }: { result: TurnResult } = $props()
  const id8 = $derived(result.record_id ? result.record_id.slice(0, 8) : null)
</script>

{#if result.citation_note_md}
  <div class="citation"><Markdown source={result.citation_note_md} /></div>
{/if}

<details class="prov">
  <summary>How this answer was made{id8 ? ` · ${id8}` : ''}</summary>
  <div class="body">
    <CarriedCard
      context={result.context ?? null}
      chatMode={result.chat_mode ?? null}
      promptVersion={result.prompt_version ?? null}
    />
    <Markdown source={result.provenance_card_md} />
    <Markdown source={result.usage_md} />
  </div>
</details>

<style>
  .citation :global(.md) {
    color: var(--warn-fg);
    font-size: var(--text-sm);
  }
  .prov {
    margin-top: 0.6rem;
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
  summary {
    cursor: pointer;
    user-select: none;
  }
  .body {
    padding: 0.3rem 0 0 0.5rem;
  }
</style>
