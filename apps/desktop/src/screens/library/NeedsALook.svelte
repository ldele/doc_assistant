<script lang="ts">
  // *Needs a look* (ROADMAP 127, docs/wireframes/needs-a-look.md S2): the papers where something may
  // be wrong and only a person can say. Each line: what is wrong, what it changes in an answer, the
  // one button that settles it, and *It's fine*, which is remembered until the finding changes. A
  // line just called fine stays with its *Undo* until the list is read again.
  import type { LibraryDocument } from '../../lib/core/types'
  import { lookKey, LOOK_BUTTONS } from '../../lib/library/needsALook'
  import { looks, sayFine, settleBy } from '../../lib/library/needsALook.svelte'
  import { filterDocs } from '../../lib/library/library'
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
    looks.documents.flatMap((l) => {
      const doc = inScope.get(l.document_id)
      return doc ? [{ doc, name: doc.title ?? doc.filename, findings: l.findings }] : []
    }),
  )
</script>

<section class="looks" aria-labelledby="looks-h">
  <h2 id="looks-h">Needs a look</h2>
  <p class="muted lead">Chat works with these papers, but something may be wrong or missing. Each line says what it changes for you.</p>
  {#if looks.error}<p class="error" role="alert">{looks.error}</p>{/if}
  {#if papers.length === 0}
    <p class="muted">{query.trim() === '' ? 'Nothing needs a look.' : `None of them matches “${query.trim()}”.`}</p>
  {/if}
  <ul class="papers">
    {#each papers.slice(0, drawn) as p (p.doc.id)}
      <li>
        <button class="name" data-doc={p.doc.id} onclick={() => onOpenDocument(p.doc.id)} type="button" use:tooltip={'Open this paper'}>{p.name}</button>
        {#each p.findings as f (f.kind)}
          {@const fine = looks.fine.has(lookKey(p.doc.id, f))}
          <div class="finding">
            {#if fine}
              <p class="muted">Marked as fine. It comes back only if something else is found.</p>
              <button class="btn" type="button" onclick={() => void sayFine(p.doc.id, f, false)} use:tooltip={'Put it back on the list'}>Undo</button>
            {:else}
              <p>{f.text} <span class="muted">{f.effect}</span></p>
              <span class="look-acts">
                <button class="btn" type="button" onclick={() => void settleBy(p.doc.id, p.name, f, onOpenDocument)} use:tooltip={LOOK_BUTTONS[f.action].tip}>{LOOK_BUTTONS[f.action].label}</button>
                <button class="btn" type="button" onclick={() => void sayFine(p.doc.id, f, true)} use:tooltip={'Take it off the list; it comes back only if something else is found'}>It’s fine</button>
              </span>
            {/if}
          </div>
        {/each}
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
  .looks {
    max-width: 62rem;
    padding: var(--space-4) 0 var(--space-5);
  }
  h2 {
    margin: 0;
    font-family: var(--font-serif);
    font-size: var(--text-title);
  }
  .lead {
    margin: 0.2rem 0 var(--space-3);
    font-size: var(--text-sm);
  }
  .error {
    color: var(--danger);
    font-size: var(--text-sm);
  }
  .papers {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .papers li {
    padding: 0.6rem 0.85rem;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
  }
  .name {
    border: none;
    background: none;
    padding: 0;
    font: inherit;
    font-size: var(--text-md);
    font-weight: 600;
    color: var(--accent);
    text-align: left;
    overflow-wrap: anywhere;
    cursor: pointer;
  }
  .name:hover {
    text-decoration: underline;
  }
  .finding {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.3rem var(--space-3);
    margin-top: 0.35rem;
  }
  .finding p {
    flex: 1 1 18rem;
    margin: 0;
    font-size: var(--text-sm);
    line-height: 1.45;
    overflow-wrap: anywhere;
  }
</style>
