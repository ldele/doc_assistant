<script lang="ts">
  // *Similar papers* at the foot of the Library's sidebar, with a paper open (ADR-080,
  // docs/wireframes/similar-papers.md): the papers that stand out as close to it, closest first, in
  // a colour of their own. It never gives a number, and never says that no paper is similar.
  import { untrack } from 'svelte'
  import type { LibraryDocument } from '../lib/core/types'
  import { docLabel, kindSign, rowFacts, tileFormat } from '../lib/library/library'
  import { openMakeFolder } from '../lib/library/folders.svelte'
  import { type SimilarRow, citedWords, noListWords, rowsOf } from '../lib/library/similar'
  import {
    foldSimilar,
    readSimilar,
    similar,
    similarNowOpen,
    similarOpenedElsewhere,
  } from '../lib/library/similar.svelte'
  import { gridStep } from '../lib/library/virtual'
  import { shell } from '../lib/shell/shell.svelte'
  import { tooltip } from '../lib/shell/tooltip'
  import Icon from './Icon.svelte'

  let {
    documents,
    paperId,
    onOpen,
  }: {
    documents: LibraryDocument[]
    paperId: string
    onOpen: (id: string) => void
  } = $props()

  $effect(() => {
    const id = paperId
    untrack(() => similarNowOpen(id))
  })
  // Again when the library changes: what stands out depends on the rest of it.
  const of = $derived(similar.whose.of)
  $effect(() => {
    void documents
    if (of === null || similar.folded || shell.status !== 'ready') return
    return readSimilar(of)
  })

  const shown = $derived(similar.shown)
  const owner = $derived(documents.find((d) => d.id === shown?.of) ?? null)
  const ownerTitle = $derived(owner?.title ?? owner?.filename ?? '')
  const why = $derived(shown ? noListWords(shown.list) : null)
  const close = $derived(shown ? rowsOf(shown.list.close, documents) : [])
  const nearest = $derived(shown ? rowsOf(shown.list.nearest, documents) : [])
  const none = $derived(shown?.list.state === 'ready' && close.length === 0)
  const rows = $derived(none || similar.more ? [...close, ...nearest] : close)

  // One Tab stop for the rows, as in a folder: the one last used, else the open paper, else the first.
  let lastId = $state<string | null>(null)
  const stop = $derived(
    [lastId, paperId].find((id) => rows.some((r) => r.doc.id === id)) ?? rows[0]?.doc.id ?? null,
  )
  let body = $state<HTMLElement | null>(null)

  function onKey(id: string, e: KeyboardEvent): void {
    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
    const to = gridStep(rows.findIndex((r) => r.doc.id === id), rows.length, 1, e.key)
    if (to === null) return
    e.preventDefault()
    lastId = rows[to].doc.id
    body?.querySelector<HTMLElement>(`[data-similar="${CSS.escape(rows[to].doc.id)}"]`)?.focus()
  }

  function press(id: string): void {
    lastId = id
    onOpen(id)
  }

  function hover(r: SimilarRow): string {
    return [`Open “${docLabel(r.doc)}”`, rowFacts(r.doc), citedWords(r.paper, ownerTitle)]
      .filter(Boolean)
      .map((s) => s.replace(/\.$/, ''))
      .join('. ')
  }

  function makeFolder(): void {
    if (shown) openMakeFolder([shown.of, ...close.map((r) => r.doc.id)])
  }
</script>

{#snippet row(r: SimilarRow, far: boolean)}
  <button
    class="paper-row"
    class:active={r.doc.id === paperId}
    class:far
    data-similar={r.doc.id}
    aria-current={r.doc.id === paperId ? 'page' : undefined}
    tabindex={r.doc.id === stop ? 0 : -1}
    onclick={() => press(r.doc.id)}
    onkeydown={(e) => onKey(r.doc.id, e)}
    type="button"
    use:tooltip={hover(r)}
  >
    <Icon name={kindSign(r.doc)} size={14} />
    <span class="title">{r.doc.title ?? r.doc.filename}</span>
    {#if tileFormat(r.doc)}<span class="type">{tileFormat(r.doc)}</span>{/if}
    {#if r.paper.cites_it || r.paper.cited_by_it}<span class="cited">cited</span>{/if}
  </button>
{/snippet}

<section class="similar" aria-label="Similar papers">
  <div class="head">
    <button
      class="fold"
      aria-expanded={!similar.folded}
      onclick={foldSimilar}
      type="button"
      use:tooltip={similar.folded ? 'List the papers closest to this one' : 'Fold this list'}
    >
      <Icon name={similar.folded ? 'chevron-right' : 'chevron-down'} size={14} />
      <Icon name="blend" size={14} />
      <span class="name">Similar papers</span>
      {#if !similar.folded && shown && shown.list.n_close > 0}
        <span class="count">{shown.list.n_close.toLocaleString('en-US')}</span>
      {/if}
    </button>
    {#if !similar.folded && close.length > 0}
      <button class="make" onclick={makeFolder} type="button" use:tooltip={'Make a folder of these papers'}>
        <Icon name="plus" size={13} /> Folder…
      </button>
    {/if}
  </div>

  {#if !similar.folded}
    <!-- Always there, so the rows do not move when a paper of the list is opened. -->
    <div class="whose">
      <span class="to">to: {ownerTitle}</span>
      {#if shown && shown.of !== paperId}
        <button class="own" onclick={() => similarOpenedElsewhere(paperId)} type="button" use:tooltip={'List the papers similar to the one that is open'}>
          List this paper’s
        </button>
      {/if}
    </div>
    <div class="body" bind:this={body}>
      {#if similar.failed}
        <p class="line" role="status">The similar papers could not be read.</p>
      {:else if why}
        <p class="line" role="status">{why}</p>
      {:else if shown}
        {#if none}<p class="line">None stands out. The nearest:</p>{/if}
        {#each close as r (r.doc.id)}{@render row(r, false)}{/each}
        {#if shown.list.n_close > close.length}
          <p class="line">and {(shown.list.n_close - close.length).toLocaleString('en-US')} more</p>
        {/if}
        {#if !none && nearest.length > 0}
          <button
            class="others"
            aria-expanded={similar.more}
            onclick={() => (similar.more = !similar.more)}
            type="button"
            use:tooltip={similar.more ? 'Hide the papers that are less close' : 'Name the next papers, which are less close'}
          >
            <Icon name={similar.more ? 'chevron-down' : 'chevron-right'} size={13} />
            {similar.more ? 'The nearest others, less close' : 'Show the nearest others'}
          </button>
        {/if}
        {#if none || similar.more}
          {#each nearest as r (r.doc.id)}{@render row(r, true)}{/each}
        {/if}
      {/if}
    </div>
  {/if}
</section>

<style>
  /* Under the folders, which scroll on their own above it: it never moves their rows. */
  .similar {
    flex: none;
    max-height: 50%;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    padding: 0.35rem 0.4rem 0.45rem;
    border-top: 2px solid var(--similar-fg);
    background: var(--similar-bg);
  }
  .head {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    flex: none;
  }
  .fold {
    font: inherit;
    font-size: var(--text-md);
    font-weight: 600;
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg);
    border-radius: 6px;
    padding: 0.2rem 0.3rem;
    min-height: 24px;
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 0.35rem;
    text-align: left;
  }
  .fold :global(.icon),
  .count {
    color: var(--similar-fg);
  }
  .name,
  .to {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .count {
    font-size: var(--text-sm);
    font-weight: 400;
  }
  .make,
  .own {
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    border: 1px solid var(--similar-fg);
    background: none;
    color: var(--fg);
    border-radius: 7px;
    padding: 0.1rem 0.45rem;
    min-height: 24px;
    flex: none;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.25rem;
  }
  .whose {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    flex: none;
    min-height: 1.7rem;
    padding-left: 0.4rem;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .to {
    flex: 1;
    min-width: 0;
  }
  .fold:hover,
  .make:hover,
  .own:hover,
  .others:hover,
  .similar :global(.paper-row:hover) {
    background: color-mix(in srgb, var(--similar-fg) 14%, transparent);
  }
  /* Six rows, then it scrolls. */
  .body {
    min-height: 0;
    max-height: 13rem;
    overflow-y: auto;
  }
  .body :global(.icon) {
    color: var(--similar-fg);
  }
  .line {
    margin: 0.1rem 0.4rem 0.2rem;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .far {
    color: var(--fg-2);
  }
  .cited {
    flex: none;
    font-size: var(--text-xs);
    line-height: 1.3;
    color: var(--similar-fg);
    border: 1px solid var(--similar-fg);
    border-radius: 4px;
    padding: 0 0.25rem;
  }
  .others {
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg-2);
    border-radius: 6px;
    padding: 0.2rem 0.4rem;
    min-height: 24px;
    width: 100%;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    text-align: left;
  }
</style>
