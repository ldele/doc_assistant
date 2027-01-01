<script lang="ts">
  // *Connections* (ADR-027 D1): the library's documents that cite this one. What it cites itself is
  // the References block at the foot of the page, and the papers similar to it are in the sidebar
  // (ADR-080): one list answers one question. A load failure is one quiet line, never a blocked page.
  import type { DocConnections } from '../../lib/core/types'
  import { getDocConnections } from '../../lib/core/api'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    docId,
    onOpenDocument,
  }: { docId: string; onOpenDocument?: (id: string) => void } = $props()

  let conn = $state<DocConnections | null>(null)
  let error = $state<string | null>(null)

  // Last-write-wins token, mirroring DocumentPage's own load guard.
  let token = 0
  $effect(() => {
    const id = docId
    conn = null
    error = null
    if (!id) return
    const mine = ++token
    void (async () => {
      try {
        const c = await getDocConnections(id)
        if (mine === token) conn = c
      } catch (e) {
        if (mine === token) error = String(e)
      }
    })()
  })

  function open(id: string): void {
    onOpenDocument?.(id)
  }
</script>

{#if error}
  <p class="connerr">Couldn’t load connections: {error}</p>
{:else if conn}
  <section class="connections" aria-label="Document connections">
    <h3>Connections</h3>
    <h4>Cited by <span class="muted">(in your library)</span></h4>
    {#if conn.cited_by.length === 0}
      <p class="muted">None of your documents cites it, as far as their reference lists could be read.</p>
    {:else}
      <ul>
        {#each conn.cited_by as d (d.document_id)}
          <li>
            <button class="doclink" onclick={() => open(d.document_id)} use:tooltip={'Open this document’s page'}>{d.title ?? d.filename}</button>
            {#if d.n_citations > 1}<span class="score">×{d.n_citations}</span>{/if}
          </li>
        {/each}
      </ul>
    {/if}
  </section>
{/if}

<style>
  /* One block among five (Metadata → Connections → Chunks → Figures → References): same
     heading treatment and spacing as its siblings, so the order reads as structure. */
  .connections {
    margin-top: 1.25rem;
  }
  h3 {
    margin: 0 0 0.5rem;
    font-size: var(--text-md);
    font-weight: 600;
    color: var(--fg);
  }
  h4 {
    margin: 0.55rem 0 0.2rem;
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--fg);
  }
  .muted {
    color: var(--fg-2);
    font-weight: 400;
    font-size: var(--text-meta);
  }
  p.muted {
    margin: 0;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  li {
    display: flex;
    align-items: baseline;
    gap: 0.4rem;
    padding: 0.12rem 0;
    min-width: 0;
  }
  .doclink {
    background: none;
    border: none;
    min-height: 24px;
    padding: 0;
    font: inherit;
    font-size: var(--text-md);
    color: var(--accent);
    cursor: pointer;
    text-align: left;
    overflow-wrap: anywhere;
    min-width: 0;
  }
  .doclink:hover {
    text-decoration: underline;
  }
  .score {
    font-size: var(--text-xs);
    color: var(--fg-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0 0.3rem;
    white-space: nowrap;
  }
  .connerr {
    color: var(--warn-fg);
    font-size: var(--text-sm);
    margin: 0 0 0.6rem;
  }
</style>
