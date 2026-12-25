<script lang="ts">
  // What *healthy*, *marginal* and *broken* mean, on the Library's Summary (ROADMAP 121), and why
  // each flagged document is flagged. The sentences are the backend's
  // (`doc_assistant.ingest.health`); the reasons are worked out from the stored passages when the
  // summary is counted. A document opens its own page: nothing here runs a fix.
  import type { FlaggedHealth } from '../../lib/core/types'
  import { getFlaggedHealth } from '../../lib/core/api/documentHealth'
  import { VERDICTS, flaggedLine, flaggedRest } from '../../lib/library/health'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    folderId,
    counted,
    onOpenDocument,
  }: {
    folderId: string | null
    /** When the summary was counted: a new count asks again. */
    counted: string
    onOpenDocument: (id: string) => void
  } = $props()

  let data = $state<FlaggedHealth | null>(null)
  let failed = $state(false)

  let token = 0
  $effect(() => {
    const id = folderId
    void counted
    const mine = ++token
    void (async () => {
      try {
        const got = await getFlaggedHealth(id)
        if (mine !== token) return
        data = got
        failed = false
      } catch {
        if (mine === token) failed = true
      }
    })()
  })
</script>

{#if failed}
  <p class="note">What the health words mean is unavailable right now.</p>
{:else if data}
  {@const rest = flaggedRest(data.total, data.shown.length)}
  <h3>Healthy, marginal, broken</h3>
  <p class="note">{data.words.about}</p>
  <dl>
    {#each VERDICTS as v (v)}
      <dt>{v}</dt>
      <dd>{data.words.meanings[v]}</dd>
    {/each}
  </dl>
  {#if data.shown.length > 0}
    <ul>
      {#each data.shown as d (d.document_id)}
        <li>
          <button class="doc" type="button" onclick={() => onOpenDocument(d.document_id)} use:tooltip={'Open this document’s page'}>
            <strong>{d.name}</strong>
            <span>{flaggedLine(d)}</span>
          </button>
        </li>
      {/each}
    </ul>
    {#if rest}<p class="note">{rest}</p>{/if}
  {/if}
{/if}

<style>
  h3 {
    margin: var(--space-3) 0 0;
    font-size: var(--text-lg);
  }
  .note {
    max-width: 52rem;
    margin: 0;
    color: var(--fg-2);
    font-size: var(--text-sm);
  }
  dl {
    display: grid;
    grid-template-columns: 5rem 1fr;
    gap: 0.2rem var(--space-2);
    margin: 0;
    font-size: var(--text-sm);
  }
  dt {
    font-weight: 600;
  }
  dd {
    margin: 0;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  .doc {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    width: 100%;
    padding: var(--space-2) var(--space-3);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    color: var(--fg);
    font: inherit;
    text-align: left;
    overflow-wrap: anywhere;
    cursor: pointer;
  }
  .doc:hover {
    background: var(--surface-2);
  }
  .doc span {
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
</style>
