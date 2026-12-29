<script lang="ts">
  // Per-document figure panel (Library L1b). Figures are addressed *separately from the text
  // chunks*: a figure is a different kind of object — an image with a caption — so it gets its
  // own panel rather than being interleaved into the chunk browser.
  //
  // The panel's job is not "show the images", it is to show **which figures the assistant can
  // actually see**. A figure enters retrieval only once it has a description, so each card
  // states that plainly and, when it is absent, why. Read-only and advisory: a load failure
  // degrades to one quiet line and never blocks the document view.
  import type { LibraryDocument, LibraryDocumentFigures } from '../../lib/core/types'
  import { getDocumentFigures } from '../../lib/core/api'
  import { API_BASE } from '../../lib/core/api/_base'
  import EditMenu from './EditMenu.svelte'
  import FigureViewer from './FigureViewer.svelte'
  import { rerunLabel } from '../../lib/library/reingest'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import { plural } from '../../lib/library/summary'
  import { tooltip } from '../../lib/shell/tooltip'

  let { docId, doc }: { docId: string; doc: LibraryDocument | null } = $props()

  let data = $state<LibraryDocumentFigures | null>(null)
  let error = $state<string | null>(null)

  // Full-size viewer (user request 2026-08-10). Only figures that have a rendered image can be
  // opened, and the viewer steps through *that* list — so ← / → never lands on a card with
  // nothing to show. `null` = closed.
  let viewerIndex = $state<number | null>(null)
  const viewable = $derived((data?.figures ?? []).filter((f) => f.has_image))

  // Last-write-wins token, mirroring Connections' own load guard: clicking through
  // documents quickly must not let a slow earlier response overwrite a newer one.
  let token = 0
  $effect(() => {
    const id = docId
    data = null
    error = null
    if (!id) return
    const mine = ++token
    void (async () => {
      try {
        const d = await getDocumentFigures(id)
        if (mine === token) data = d
      } catch (e) {
        if (mine === token) error = String(e)
      }
    })()
  })

  function imageUrl(figureId: string): string {
    return `${API_BASE}/api/figures/${encodeURIComponent(figureId)}`
  }
</script>

<section class="figures">
  <h3>
    Figures
    {#if data}
      <span class="count">
        {data.total}
        {#if data.total > 0}
          · {data.retrievable_count} searchable
        {/if}
      </span>
    {/if}
    <EditMenu
      section="Figures"
      items={[{ label: 'Re-run…', tip: 'Look for the figures of this document again', run: () => openRerun([docId], rerunLabel(doc), ['figures']), off: false }]}
    />
  </h3>

  {#if error}
    <p class="quiet">Figures unavailable.</p>
  {:else if data === null}
    <p class="quiet">Loading…</p>
  {:else if data.total === 0}
    <!-- An honest empty state: no figures detected is an ordinary outcome, not a failure. -->
    <p class="quiet">No figures detected in this document.</p>
  {:else}
    {#if data.missing_image_count > 0}
      <!-- Inform, don't block: the rows are still listed below, and a figure the assistant can
           already describe stays searchable without its picture. Name the *cheap* part: "Figure
           images" re-renders the recorded region and touches nothing else, where "Figures"
           detects them again and can drop a description whose region moved (KI-50/KI-55). -->
      <p class="warn">
        {plural(data.missing_image_count, 'figure has', 'figures have')} lost
        {data.missing_image_count === 1 ? 'its image' : 'their images'} — re-run
        <strong>Figure images</strong> to put {data.missing_image_count === 1 ? 'it' : 'them'} back. Descriptions and
        search are unaffected.
      </p>
    {/if}
    <ul class="grid">
      {#each data.figures as fig (fig.id)}
        <li class="card" class:dim={!fig.retrievable}>
          {#if fig.has_image}
            <button
              class="zoom"
              type="button"
              use:tooltip={'Open this figure full size'}
              onclick={() => (viewerIndex = viewable.findIndex((v) => v.id === fig.id))}
            >
              <img src={imageUrl(fig.id)} alt={fig.caption ?? `Figure on page ${fig.page}`} loading="lazy" />
            </button>
          {:else}
            <div class="noimage">no image</div>
          {/if}
          <div class="meta">
            <span class="page">p{fig.page}</span>
            {#if fig.kind}<span class="kind">{fig.kind}</span>{/if}
            {#if fig.retrievable}
              <span class="badge ok" title="This figure is searchable: the assistant can find and cite it">searchable</span>
            {:else}
              <span class="badge off" title={fig.not_retrievable_reason ?? ''}>not searchable</span>
            {/if}
          </div>
          {#if fig.caption}<p class="caption">{fig.caption}</p>{/if}
          {#if !fig.retrievable && fig.not_retrievable_reason}
            <p class="reason">{fig.not_retrievable_reason}</p>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</section>

{#if viewerIndex !== null && viewable.length > 0}
  <FigureViewer
    figures={viewable}
    index={viewerIndex}
    onIndex={(i) => (viewerIndex = i)}
    onClose={() => (viewerIndex = null)}
  />
{/if}

<style>
  .figures {
    margin-top: 1.25rem;
  }
  h3 {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    font-size: var(--text-md);
    margin: 0 0 0.5rem;
  }
  .count {
    font-weight: 400;
    opacity: 0.65;
    font-size: var(--text-sm);
  }
  .quiet {
    opacity: 0.6;
    font-size: var(--text-md);
  }
  .warn {
    font-size: var(--text-sm);
    opacity: 0.85;
  }
  .grid {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 0.75rem;
  }
  .card {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.5rem;
    overflow: hidden;
  }
  /* Not-searchable figures stay visible but read as secondary — the point is that the
     difference is legible at a glance, not that they are hidden. */
  .card.dim {
    opacity: 0.72;
  }
  /* The whole thumbnail is the affordance — a separate "expand" icon would be a second target
     for the thing the reader is already pointing at. */
  .zoom {
    display: block;
    width: 100%;
    padding: 0;
    border: none;
    background: none;
    cursor: zoom-in;
    border-radius: 3px;
  }
  .zoom:hover img {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  img {
    width: 100%;
    height: auto;
    max-height: 180px;
    object-fit: contain;
    background: var(--paper);
    border-radius: 3px;
  }
  .noimage {
    height: 72px;
    display: grid;
    place-items: center;
    font-size: var(--text-meta);
    opacity: 0.5;
    border: 1px dashed var(--border);
    border-radius: 3px;
  }
  .meta {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    margin-top: 0.4rem;
    font-size: var(--text-xs);
  }
  .page,
  .kind {
    opacity: 0.65;
  }
  .badge {
    margin-left: auto;
    padding: 0.05rem 0.35rem;
    border-radius: 3px;
    font-size: var(--text-xs);
    white-space: nowrap;
  }
  .badge.ok {
    background: color-mix(in srgb, var(--ok-fg) 25%, transparent);
  }
  .badge.off {
    background: color-mix(in srgb, var(--fg-2) 25%, transparent);
  }
  .caption {
    font-size: var(--text-meta);
    margin: 0.35rem 0 0;
    line-height: 1.35;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .reason {
    font-size: var(--text-xs);
    opacity: 0.62;
    margin: 0.3rem 0 0;
  }
</style>
