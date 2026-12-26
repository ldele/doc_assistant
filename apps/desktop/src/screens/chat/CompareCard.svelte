<script lang="ts">
  // The retrieval comparison (feature-ab-compare-sandbox.md): the passages one question finds under
  // the trial settings, beside the defaults. One list, what the settings change first
  // (lib/chat/compare.ts, tested); it was two columns that repeated the same passages side by side.
  // Retrieval only, no answer. Read-only.
  import type { CompareResult, CompareRow } from '../../lib/core/types'
  import Icon from '../../shell/Icon.svelte'
  import Passage from './Passage.svelte'
  import { compareGroups, foundFewer, moved, shownSource } from '../../lib/chat/compare'
  import { tooltip } from '../../lib/shell/tooltip'

  let { result, onClose }: { result: CompareResult; onClose: () => void } = $props()

  const groups = $derived(compareGroups(result.rows))
  const same = $derived(groups.length === 1 && groups[0].id === 'both')
  const fewer = $derived(foundFewer(result))
  const side = (e: CompareResult['eff_a']): string =>
    `${e.top_k} passages${e.use_multi_query ? ', with reworded questions' : ''}`
</script>

{#snippet passages(rows: CompareRow[])}
  <ol>
    {#each rows as row (row.identity)}
      {@const s = shownSource(row)}
      {#if s}
        <li>
          <div class="top">
            <span class="cite">{s.citation}</span>
            {#if moved(row)}<span class="meta">{moved(row)}</span>{/if}
            <span class="meta">relevance {s.score.toFixed(2)}</span>
          </div>
          <Passage text={s.excerpt} />
        </li>
      {/if}
    {/each}
  </ol>
{/snippet}

<section class="card" aria-label="Retrieval comparison">
  <div class="head">
    <div>
      <h3>Your settings beside the defaults</h3>
      <p class="q">“{result.query}”</p>
    </div>
    <button class="btn btn-quiet btn-icon" onclick={onClose} aria-label="Close comparison" type="button" use:tooltip={'Close the comparison'}>
      <Icon name="x" size={15} />
    </button>
  </div>
  <p class="line"><strong>Yours:</strong> {side(result.eff_b)} · <strong>Defaults:</strong> {side(result.eff_a)}</p>
  {#if result.scope_label}
    <!-- ADR-025 F2: both sides were retrieved inside this folder. Without the line the card
         reads as a whole-library comparison, which is not what was run. -->
    <p class="line">Both searched <strong>{result.scope_label}</strong> only.</p>
  {/if}
  {#if result.note}<p class="line">{result.note}</p>{/if}
  {#if fewer}<p class="line">{fewer}</p>{/if}

  {#if groups.length === 0}
    <p class="line">Neither found a passage for this question.</p>
  {/if}
  {#each groups as g (g.id)}
    {#if g.id === 'both' && !same}
      <details>
        <summary>{g.title} · {g.rows.length}</summary>
        {@render passages(g.rows)}
      </details>
    {:else}
      <h4>{g.title} · {g.rows.length}</h4>
      {@render passages(g.rows)}
    {/if}
  {/each}

  <p class="foot">
    Relevance is how well a passage matches your question (0 to 1), not a judgement of the source.
    One question is an indication, not a verdict on the settings.
  </p>
</section>

<style>
  .card {
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
    padding: var(--space-3) var(--space-4);
    margin: var(--space-3) 0;
    font-size: var(--text-sm);
  }
  .head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: var(--space-2);
  }
  h3 {
    margin: 0;
    font-size: var(--text-lg);
  }
  .q {
    margin: 0;
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .line {
    margin: var(--space-2) 0 0;
    color: var(--fg-2);
  }
  .line strong {
    font-weight: 600;
    color: var(--fg);
  }
  h4,
  summary {
    margin: var(--space-4) 0 0;
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--fg);
  }
  summary {
    cursor: pointer;
    line-height: 24px;
  }
  ol {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li {
    padding: var(--space-3) 0;
    border-bottom: 1px solid var(--border);
  }
  li:last-child {
    border-bottom: none;
  }
  .top {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0 var(--space-3);
  }
  .cite {
    flex: 1 1 12rem;
    min-width: 0;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .meta {
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .foot {
    margin: var(--space-3) 0 0;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
</style>
