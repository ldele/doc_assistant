<script lang="ts">
  // *Mentions* (ADR-059, choice 4): every place the library mentions one concept, by document, each
  // with how it was found and a way to open it. Read when opened, never stored. What only might be
  // a mention is shown and not counted; what was read as something else is set apart with its
  // reason. A dialog over the concept panel, so the graph is where it was on closing.
  import type { ConceptMentions, LibraryDocument } from '../../lib/core/types'
  import { getConceptMentions } from '../../lib/core/api'
  import { graphCountNote, mentionReason, mentionSummary, placesByRole, plain, roleTitle } from '../../lib/graph/mentions'
  import Dialog from '../../shell/Dialog.svelte'
  import Icon from '../../shell/Icon.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    conceptId,
    name,
    graphDocs,
    documents,
    onOpenPassage,
    onClose,
  }: {
    conceptId: string
    name: string
    /** The documents the graph counts for it, to say so when this list finds another number. */
    graphDocs: number
    documents: LibraryDocument[]
    onOpenPassage: (chunkKey: string) => void
    onClose: () => void
  } = $props()

  const FIRST = 6
  let found = $state<ConceptMentions | null>(null)
  let offset = $state(0)
  let loading = $state(true)
  let error = $state<string | null>(null)
  let openDoc = $state<string | null>(null)
  let all = $state<Record<string, boolean>>({})

  const titles = $derived(new Map(documents.map((d) => [d.id, d.title || d.filename])))
  const more = $derived(found ? found.documents_using - found.offset - found.page_size : 0)

  $effect(() => {
    const id = conceptId
    const from = offset
    let stale = false
    loading = true
    getConceptMentions(id, from)
      .then((m) => {
        if (stale) return
        found = m
        error = null
        openDoc = m.documents[0]?.document_id ?? null
      })
      .catch((e) => {
        if (!stale) error = e instanceof Error ? e.message : String(e)
      })
      .finally(() => {
        if (!stale) loading = false
      })
    return () => {
      stale = true
    }
  })
</script>

<Dialog label={`Mentions of ${name}`} width="46rem" height="min(86vh, 720px)" gap="var(--space-3)" {onClose}>
  <div class="dialog-head">
    <h2 class="dialog-title">Mentions of {name}</h2>
    <button class="close" onclick={onClose} aria-label="Close" type="button" use:tooltip={'Close Mentions'}>
      <Icon name="x" size={16} />
    </button>
  </div>
  <div class="body" aria-busy={loading}>
    {#if loading}
      <p class="muted" role="status">Reading your documents…</p>
    {:else if error}
      <p class="muted" role="alert">{error}</p>
    {:else if found?.index_missing}
      <p class="muted">The search index is still being built. Try again in a moment.</p>
    {:else if found && found.documents.length === 0}
      <p class="muted">No document in your library uses it.</p>
    {:else if found}
      <p class="muted">{mentionSummary(found)}. {graphCountNote(found, graphDocs)}</p>
      <ul class="plain-list docs">
        {#each found.documents as d (d.document_id)}
          <li>
            <button
              class="doc"
              type="button"
              aria-expanded={openDoc === d.document_id}
              onclick={() => (openDoc = openDoc === d.document_id ? null : d.document_id)}
              use:tooltip={openDoc === d.document_id ? 'Hide its mentions' : 'Show its mentions'}
            >
              <Icon name="file-text" size={14} />
              <span class="title">{titles.get(d.document_id) ?? 'A document no longer in your library'}</span>
              <span class="muted">{d.counted > 0 ? d.counted.toLocaleString('en-US') : 'not counted'}</span>
            </button>
            {#if openDoc === d.document_id}
              {#each placesByRole(d) as g (g.role)}
                {@const key = `${d.document_id}:${g.role}`}
                {@const limit = all[key] ? g.places.length : g.role === 'counts' ? FIRST : 2}
                <h3>{g.total.toLocaleString('en-US')} {roleTitle(g.role)}</h3>
                <ul class="plain-list places">
                  {#each g.places.slice(0, limit) as p, i (i)}
                    <li>
                      <button class="place" type="button" onclick={() => onOpenPassage(p.chunk_key)} use:tooltip={'Open this passage in the document'}>
                        <span>…{plain(p.before)}<mark>{plain(p.text)}</mark>{plain(p.after)}…</span>
                        <span class="how muted">{mentionReason(p)}</span>
                      </button>
                    </li>
                  {/each}
                </ul>
                {#if g.places.length > limit}
                  <button class="linkish more" type="button" onclick={() => (all = { ...all, [key]: true })} use:tooltip={'Show the rest for this document'}>
                    Show {g.places.length - limit} more
                  </button>
                {:else if g.total > g.places.length && limit === g.places.length}
                  <p class="muted">The first {g.places.length} are shown.</p>
                {/if}
              {/each}
            {/if}
          </li>
        {/each}
      </ul>
      {#if offset > 0 || more > 0}
        <div class="pages">
          <button class="btn" type="button" disabled={offset === 0} onclick={() => (offset = Math.max(0, offset - (found?.page_size ?? 0)))} use:tooltip={'The documents before these'}>Previous documents</button>
          <button class="btn" type="button" disabled={more <= 0} onclick={() => (offset += found?.page_size ?? 0)} use:tooltip={'The documents after these'}>Next documents</button>
        </div>
      {/if}
    {/if}
  </div>
</Dialog>

<style>
  .close {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    min-height: 24px;
    border: none;
    background: none;
    color: var(--fg-2);
    cursor: pointer;
  }
  .body {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
  }
  .docs > li {
    border-top: 1px solid var(--border);
    padding: 0.35rem 0;
  }
  .doc,
  .place {
    width: 100%;
    border: none;
    background: none;
    color: var(--fg);
    font: inherit;
    text-align: left;
    cursor: pointer;
    min-height: 24px;
  }
  .doc {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .title {
    flex: 1;
    min-width: 0;
    font-weight: 600;
  }
  h3 {
    margin: 0.5rem 0 0.2rem 1.4rem;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .places {
    margin-left: 1.4rem;
  }
  .place {
    display: block;
    padding: 0.3rem 0.4rem;
    border-radius: var(--radius-sm);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .place:hover {
    background: var(--surface-2);
  }
  .how {
    display: block;
    font-size: var(--text-meta);
  }
  mark {
    background: var(--mark-bg);
    color: inherit;
    border-radius: 3px;
  }
  .more {
    margin-left: 1.8rem;
  }
  .pages {
    display: flex;
    justify-content: space-between;
    margin-top: var(--space-3);
  }
</style>
