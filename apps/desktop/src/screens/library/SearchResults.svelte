<script lang="ts">
  // The sidebar while a paper is open and something is typed in its search box (ROADMAP 127,
  // docs/wireframes/library-search.md): where the words are in this paper, then the other papers
  // whose title, authors or file name has them. App composes it into the sidebar's frame, as the
  // Chat tab's list. Pressing a page opens the source pane there; pressing a paper opens it, and
  // the search stays, now about that one.
  //
  // The arrow keys go through both groups from the box itself (`onKey`, which the box calls): a page
  // is shown as it is reached, and a paper only on Enter, since opening it leaves this one.
  import { tick } from 'svelte'
  import type { LibraryDocument } from '../../lib/core/types'
  import {
    cutAt,
    findRows,
    foundCount,
    leadOf,
    moreLines,
    nothingFound,
    PAPERS_SHOWN,
    stepRow,
    titlesFirst,
    unreadPages,
    type FindRow,
  } from '../../lib/library/findInPaper'
  import { paperFind, showLine } from '../../lib/library/findInPaper.svelte'
  import { authorLabel, filterDocs } from '../../lib/library/library'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    docId,
    query,
    documents,
    onOpenDocument,
    onPressLine,
    onShowPapers,
    onSearchInside,
  }: {
    docId: string
    query: string
    documents: LibraryDocument[]
    onOpenDocument: (id: string) => void
    /** A page was pressed, not reached with the arrows: a sidebar over the page gets out of its way. */
    onPressLine: () => void
    /** Leave the paper for the Library, which the same words narrow. */
    onShowPapers: () => void
    /** The search window, with the same words, for what every paper says. */
    onSearchInside: () => void
  } = $props()

  const words = $derived(query.trim())
  const papers = $derived(titlesFirst(filterDocs(documents, words).filter((d) => d.id !== docId), words))
  const find = $derived(paperFind.answer)
  let all = $state(false)
  let chosen = $state<string | null>(null)
  $effect(() => {
    void words
    void docId
    all = false
    chosen = null
  })
  const rows = $derived(findRows(find, all, papers))
  const lines = $derived(rows.filter((r) => r.kind === 'line'))
  const named = $derived(rows.filter((r) => r.kind === 'paper'))
  const none = $derived(nothingFound(find))
  const unread = $derived(unreadPages(find))
  const more = $derived(moreLines(find, all))

  let listEl = $state<HTMLElement | null>(null)

  function choose(row: FindRow, open: boolean): void {
    chosen = row.key
    if (row.kind === 'line') showLine(docId, row.line)
    else if (open) onOpenDocument(row.doc.id)
    void tick().then(() => listEl?.querySelector('.active')?.scrollIntoView({ block: 'nearest' }))
  }

  /** A key pressed in the search box; true when it was for this list. */
  export function onKey(e: KeyboardEvent): boolean {
    if (e.isComposing || e.ctrlKey || e.metaKey || e.altKey) return false
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const row = stepRow(rows, chosen, e.key === 'ArrowDown' ? 1 : -1)
      if (row) choose(row, false)
      return true
    }
    if (e.key === 'Enter') {
      // Again and again, Enter goes on to the next page, as in any window's own search.
      const at = rows.find((r) => r.key === chosen)
      const row = at?.kind === 'paper' ? at : stepRow(rows, chosen, e.shiftKey ? -1 : 1)
      if (row) choose(row, row.key === chosen || rows[0].kind === 'paper')
      return true
    }
    return false
  }

  const byline = (d: LibraryDocument): string => [authorLabel(d), d.year].filter(Boolean).join(' · ')
</script>

{#snippet marked(text: string)}
  {@const cut = cutAt(text, words)}
  {#if cut}{cut[0]}<mark>{cut[1]}</mark>{cut[2]}{:else}{text}{/if}
{/snippet}

<div class="results" bind:this={listEl}>
  <section aria-label="In this paper">
    <p class="group"><span>In this paper</span><span>{foundCount(find)}</span></p>
    <div role="status">
      {#if paperFind.failed}
        <p class="note">The search in this paper did not answer. Type again to retry.</p>
      {:else if none}
        <p class="note">{none}</p>
      {/if}
      {#if unread}<p class="note unread">{unread}</p>{/if}
    </div>
    {#each lines as row (row.key)}
      {@const line = row.line}
      <button
        class="row"
        class:active={chosen === row.key}
        aria-current={chosen === row.key ? 'true' : undefined}
        onclick={() => {
          choose(row, true)
          onPressLine()
        }}
        type="button"
        use:tooltip={find?.pages ? 'Show this page, with the words marked' : 'Show the text around this place'}
      >
        {#if line.page !== null}<span class="page">p. {line.page}</span>{/if}
        <span class="said">{leadOf(line.before)}<mark>{line.match}</mark>{line.after}</span>
        {#if line.count > 1}<span class="times" aria-label={`${line.count} times`}>{line.count}×</span>{/if}
      </button>
    {/each}
    {#if more}
      <button class="more" onclick={() => (all = !all)} type="button" use:tooltip={all ? 'Show the first ones only' : 'List them all'}>{more}</button>
    {/if}
  </section>

  <section aria-label="Other papers">
    <p class="group"><span>Other papers</span><span>{papers.length.toLocaleString('en-US')}</span></p>
    {#if papers.length === 0}
      <p class="note">No title or author has it.</p>
    {/if}
    {#each named as row (row.key)}
      <button
        class="row paper"
        class:active={chosen === row.key}
        aria-current={chosen === row.key ? 'true' : undefined}
        onclick={() => choose(row, true)}
        type="button"
        use:tooltip={'Open this paper; the search stays'}
      >
        <span class="title">{@render marked(row.doc.title ?? row.doc.filename)}</span>
        <span class="by">{@render marked(byline(row.doc))}</span>
      </button>
    {/each}
    {#if papers.length > PAPERS_SHOWN}
      <button class="more" onclick={onShowPapers} type="button" use:tooltip={'Leave this paper and list them in the Library'}>
        Show all {papers.length.toLocaleString('en-US')} in the Library
      </button>
    {/if}
    <button class="more" onclick={onSearchInside} type="button" use:tooltip={'Open the search window with these words'}>
      Search inside all papers…
    </button>
  </section>
</div>

<style>
  .results {
    flex: 1;
    overflow-y: auto;
    padding: 0.4rem;
  }
  .group {
    display: flex;
    justify-content: space-between;
    gap: var(--space-2);
    margin: 0.5rem 0.55rem 0.2rem;
    font-size: var(--text-meta);
    font-weight: 600;
    color: var(--fg-2);
  }
  .note {
    margin: 0.15rem 0.55rem;
    font-size: var(--text-sm);
    line-height: 1.4;
    color: var(--fg-2);
  }
  .unread {
    color: var(--warn-fg);
  }
  .row {
    display: flex;
    gap: 0.5rem;
    width: 100%;
    padding: 0.35rem 0.55rem;
    border: 1px solid transparent;
    border-radius: 8px;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-sm);
    line-height: 1.4;
    text-align: left;
    cursor: pointer;
  }
  .row:hover {
    background: var(--surface);
  }
  .row.active {
    background: var(--surface-2);
    border-color: var(--accent);
  }
  .page {
    flex: none;
    min-width: 2rem;
    color: var(--fg-2);
    white-space: nowrap;
  }
  .said {
    flex: 1;
    min-width: 0;
    overflow-wrap: anywhere;
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    overflow: hidden;
  }
  .times {
    flex: none;
    color: var(--fg-2);
  }
  .paper {
    flex-direction: column;
    gap: 0.05rem;
  }
  .title {
    overflow-wrap: anywhere;
  }
  .by {
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  mark {
    background: var(--mark-bg);
    color: inherit;
    border-radius: 2px;
  }
  .more {
    padding: 0.3rem 0.55rem;
    border: none;
    border-radius: 6px;
    background: none;
    color: var(--accent);
    font: inherit;
    font-size: var(--text-sm);
    text-align: left;
    cursor: pointer;
  }
  .more:hover {
    background: var(--surface);
  }
</style>
