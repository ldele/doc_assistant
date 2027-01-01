<script lang="ts">
  // *Metadata to check* (the owner, 2026-12-29): the papers whose title, authors or year is missing
  // or does not read right, each with what is wrong, *Edit…* and *It's fine*, so a library's metadata
  // is put right from one list. A paper leaves it when it is corrected; one just called fine stays,
  // with its *Undo*, until the list is read again. The marks are those of a paper's own page.
  import type { LibraryDocument } from '../../lib/core/types'
  import { checkText } from '../../lib/library/documentpage'
  import { openEditMetadata } from '../../lib/library/documents.svelte'
  import { filterDocs } from '../../lib/library/library'
  import { lookKey } from '../../lib/library/needsALook'
  import { looks, sayFine } from '../../lib/library/needsALook.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    documents,
    query,
    onOpenDocument,
  }: {
    /** The papers of the library, or of the open folder. */
    documents: LibraryDocument[]
    query: string
    onOpenDocument: (id: string) => void
  } = $props()

  /** A list drawn whole: past this many, the rest is behind a button. */
  const DRAWN = 100
  let drawn = $state(DRAWN)

  const inScope = $derived(new Map(filterDocs(documents, query).map((d) => [d.id, d])))
  const papers = $derived(
    looks.metadata
      .flatMap((m) => {
        const doc = inScope.get(m.document_id)
        return doc ? [{ doc, name: doc.title ?? doc.filename, fields: m.fields }] : []
      })
      .sort((a, b) => a.name.localeCompare(b.name)),
  )
</script>

<section class="tofix" aria-labelledby="tofix-h">
  <h2 class="dialog-title" id="tofix-h">Metadata to check</h2>
  <p class="muted about">Answers and references show these details. A re-run keeps what you write.</p>
  {#if looks.error}<p class="small-err" role="alert">{looks.error}</p>{/if}
  {#if papers.length === 0}
    <p class="muted">{query.trim() === '' ? 'Nothing left to check.' : `None of them matches “${query.trim()}”.`}</p>
  {/if}
  <ul class="papers">
    {#each papers.slice(0, drawn) as p (p.doc.id)}
      <li>
        <div class="what">
          <button class="paper" data-doc={p.doc.id} onclick={() => onOpenDocument(p.doc.id)} type="button" use:tooltip={'Open this paper'}>{p.name}</button>
          {#each p.fields as f (f.kind)}
            {@const fine = looks.fine.has(lookKey(p.doc.id, f))}
            <p class="field">
              {#if fine}
                <span class="muted">Marked as fine.</span>
                <button class="btn btn-quiet" type="button" onclick={() => void sayFine(p.doc.id, f, false)} use:tooltip={'Put it back on the list'}>Undo</button>
              {:else}
                <span class="tocheck">{checkText(f)}</span>
                {#if !f.missing}<span class="muted found">{p.doc[f.field]}</span>{/if}
                <button class="btn btn-quiet" type="button" onclick={() => void sayFine(p.doc.id, f, true)} use:tooltip={'It is right as it is: take it off this list'}>It’s fine</button>
              {/if}
            </p>
          {/each}
        </div>
        <button class="btn" type="button" aria-label={`Edit the metadata of ${p.name}`} onclick={() => openEditMetadata(p.doc.id)} use:tooltip={'Write the title, authors or year yourself'}>Edit…</button>
      </li>
    {/each}
  </ul>
  {#if papers.length > drawn}
    <button class="btn" type="button" onclick={() => (drawn += DRAWN)} use:tooltip={'List the next ones'}>
      Show more ({(papers.length - drawn).toLocaleString('en-US')} left)
    </button>
  {/if}
</section>

<style>
  .papers {
    margin: 0;
    padding: 0;
    border-bottom: 1px solid var(--border);
    list-style: none;
  }
  .tofix {
    max-width: 62rem;
    padding: var(--space-4) 0;
  }
  .about {
    margin: 0.2rem 0 var(--space-2);
    font-size: var(--text-sm);
  }
  li {
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: 0.55rem 0;
    border-top: 1px solid var(--border);
  }
  .what {
    flex: 1;
    min-width: 0;
  }
  .paper {
    padding: 0;
    border: none;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-md);
    text-align: left;
    overflow-wrap: anywhere;
    cursor: pointer;
  }
  .paper:hover {
    color: var(--accent);
  }
  .field {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0.2rem 0 0;
    font-size: var(--text-sm);
  }
  .found {
    flex: 0 1 auto;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
</style>
