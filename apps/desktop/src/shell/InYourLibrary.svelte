<script lang="ts">
  // *In your library?*, the search window's row for what was typed: on request, whether the
  // library covers it, and the nearest documents and passages, each a door. The search beside it
  // reads titles and names; this one reads the documents themselves (one search, no model).
  import type { InLibrary } from '../lib/core/types'
  import { checkInLibrary } from '../lib/core/api'
  import { checkLine, passageLine } from '../lib/shell/inLibrary'
  import { tooltip } from '../lib/shell/tooltip'
  import Door from './Door.svelte'

  let {
    query,
    onOpenDocument,
    onOpenPassage,
  }: {
    query: string
    onOpenDocument: (documentId: string) => void
    onOpenPassage: (chunkKey: string) => void
  } = $props()

  const asked = $derived(query.trim())
  let last = $state<{ asked: string; check: InLibrary | null; error: string | null } | null>(null)
  // An answer belongs to the words it was asked for: typing on takes it away.
  const shown = $derived(last !== null && last.asked === asked ? last : null)
  const line = $derived(shown?.check ? checkLine(shown.check) : null)

  async function check(): Promise<void> {
    const question = asked
    last = { asked: question, check: null, error: null }
    try {
      const got = await checkInLibrary(question)
      if (last?.asked === question) last = { asked: question, check: got, error: null }
    } catch (e) {
      // `fetch` throws a TypeError when nothing answered at all.
      const silent = e instanceof TypeError || !(e instanceof Error)
      const error = silent ? 'No answer from the engine.' : e.message
      if (last?.asked === question) last = { asked: question, check: null, error }
    }
  }

  /** Enter on a button here presses it; the window's own Enter opens the highlighted result. */
  function ownEnter(node: HTMLElement): { destroy: () => void } {
    const keep = (e: KeyboardEvent) => {
      if (e.key === 'Enter') e.stopPropagation()
    }
    node.addEventListener('keydown', keep)
    return { destroy: () => node.removeEventListener('keydown', keep) }
  }
</script>

{#if asked !== ''}
  <section class="inlibrary" aria-label="In your library?" use:ownEnter>
    {#if shown === null}
      <button
        class="btn"
        type="button"
        onclick={() => void check()}
        use:tooltip={'Look inside your documents for this, not only in their titles. No model is asked.'}
      >
        In your library?
      </button>
    {:else}
      <p role="status">
        <span class="muted">In your library?</span>
        {#if line}<strong>{line.verdict}</strong> {line.detail}
        {:else if shown.error}{shown.error}
        {:else}Looking…{/if}
      </p>
      {#if shown.error}
        <button class="btn" type="button" onclick={() => void check()} use:tooltip={'Look again'}>Try again</button>
      {/if}
      {#each shown.check?.documents ?? [] as d (d.document_id ?? d.title)}
        {@const id = d.document_id}
        <Door
          text={d.title}
          tip={`Open “${d.title}” in the Library`}
          onOpen={id === null ? null : () => onOpenDocument(id)}
        />
        {#each d.passages as p, i (p.chunk_key ?? i)}
          {@const key = p.chunk_key}
          <Door
            passage
            text={passageLine(p)}
            tip={'Open the document at this passage'}
            onOpen={key === null ? null : () => onOpenPassage(key)}
          />
        {/each}
      {/each}
    {/if}
  </section>
{/if}

<style>
  .inlibrary {
    flex: none;
    max-height: 22rem;
    overflow-y: auto;
    padding: var(--space-2) var(--space-1);
    border-bottom: 1px solid var(--border);
  }
  .inlibrary > p {
    margin: 0 0 var(--space-1);
    font-size: var(--text-sm);
  }
</style>
