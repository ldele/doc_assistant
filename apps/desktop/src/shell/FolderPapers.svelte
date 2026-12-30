<script lang="ts">
  // The documents of one unfolded folder in the Library's sidebar (ROADMAP 133): all of them, in the
  // list's order, scrolling with the sidebar. The open one is marked where it stands; no row moves.
  // Only the rows near the view are drawn, as in the grid (`virtual.ts`), so a folder of thousands
  // costs what a small one does.
  import { tick, untrack } from 'svelte'
  import type { LibraryDocument } from '../lib/core/types'
  import { bookLength, docLabel, rowFacts, tileFormat } from '../lib/library/library'
  import { gridStep, listWindow } from '../lib/library/virtual'
  import { tooltip } from '../lib/shell/tooltip'
  import Icon from './Icon.svelte'

  let {
    documents,
    name,
    paperId,
    follow,
    scroller,
    layout,
    onOpen,
  }: {
    documents: LibraryDocument[]
    /** The folder's name, for a screen reader. */
    name: string
    paperId: string | null
    /** Bring the open paper into view here: it can be in several unfolded folders. */
    follow: boolean
    /** What scrolls: the whole tree. */
    scroller: HTMLElement | null
    /** Changes when a folder above folds or unfolds, which moves this list without a scroll. */
    layout: string
    onOpen: (id: string) => void
  } = $props()

  let outer = $state<HTMLElement | null>(null)
  let pitch = $state<number | null>(null)
  let viewTop = $state(0)
  let viewHeight = $state(0)
  const win = $derived(listWindow(documents.length, 1, pitch, viewTop, viewHeight, viewHeight || 800))
  const shown = $derived(documents.slice(win.start, win.end))

  // One Tab stop for the whole list, on the row last used, else the open paper, else the first drawn.
  let lastId = $state<string | null>(null)
  const stop = $derived.by(() => {
    for (const id of [lastId, paperId]) if (id !== null && shown.some((d) => d.id === id)) return id
    return shown[0]?.id ?? null
  })

  function readView(): void {
    if (!outer || !scroller) return
    viewTop = scroller.getBoundingClientRect().top - outer.getBoundingClientRect().top
    viewHeight = scroller.clientHeight
    const row = outer.querySelector('.paper')?.getBoundingClientRect().height ?? 0
    if (row > 0 && (pitch === null || Math.abs(row - pitch) > 0.1)) pitch = row
  }
  $effect(() => {
    const s = scroller
    if (!s || !outer) return
    const sizes = new ResizeObserver(readView)
    s.addEventListener('scroll', readView, { passive: true })
    sizes.observe(s)
    sizes.observe(outer)
    untrack(readView)
    return () => {
      s.removeEventListener('scroll', readView)
      sizes.disconnect()
    }
  })
  $effect(() => {
    void layout
    void tick().then(readView)
  })

  function rowOf(id: string): HTMLElement | null {
    return outer?.querySelector<HTMLElement>(`[data-paper="${CSS.escape(id)}"]`) ?? null
  }

  /** The row of a document, brought into view if it is not: `center` for one the reader did not
   *  press, so its neighbours show too, `nearest` for the next one by key. */
  async function reveal(id: string, block: 'center' | 'nearest'): Promise<HTMLElement | null> {
    const at = documents.findIndex((d) => d.id === id)
    if (at < 0) return null
    await tick()
    readView()
    if (rowOf(id) === null && pitch !== null && outer && scroller) {
      scroller.scrollTop += at * pitch - viewTop - viewHeight / 2
      readView()
      await tick()
    }
    const row = rowOf(id)
    if (!row || !scroller) return row
    const box = scroller.getBoundingClientRect()
    const r = row.getBoundingClientRect()
    // The folder's own row stays at the top and covers what is under it.
    if (r.top < box.top + r.height || r.bottom > box.bottom) row.scrollIntoView({ block })
    return row
  }

  $effect(() => {
    if (follow && paperId !== null && scroller) {
      const id = paperId
      untrack(() => void reveal(id, 'center'))
    }
  })

  async function onKey(id: string, e: KeyboardEvent): Promise<void> {
    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
    const to = gridStep(documents.findIndex((d) => d.id === id), documents.length, 1, e.key)
    if (to === null) return
    e.preventDefault()
    lastId = documents[to].id
    ;(await reveal(documents[to].id, 'nearest'))?.focus({ preventScroll: true })
  }

  function open(id: string): void {
    lastId = id
    onOpen(id)
  }

  function hover(d: LibraryDocument): string {
    const facts = rowFacts(d)
    return `Open “${docLabel(d)}”${facts ? `. ${facts}` : ''}`
  }
</script>

<div
  class="papers"
  role="group"
  aria-label={`Documents in ${name}`}
  bind:this={outer}
  style:padding-top="{win.padTop}px"
  style:padding-bottom="{win.padBottom}px"
>
  {#each shown as d (d.id)}
    <button
      class="paper"
      class:active={d.id === paperId}
      data-paper={d.id}
      aria-current={d.id === paperId ? 'page' : undefined}
      tabindex={d.id === stop ? 0 : -1}
      onclick={() => open(d.id)}
      onkeydown={(e) => void onKey(d.id, e)}
      type="button"
      use:tooltip={hover(d)}
    >
      <Icon name={bookLength(d) ? 'book' : 'file-text'} size={14} />
      <span class="title">{d.title ?? d.filename}</span>
      {#if tileFormat(d)}<span class="type">{tileFormat(d)}</span>{/if}
    </button>
  {:else}
    <p class="none">No documents in it yet.</p>
  {/each}
</div>

<style>
  /* The line under the folder's arrow says how far the folder goes, in a list longer than the view. */
  .papers {
    margin-left: 0.95rem;
    border-left: 1px solid var(--border);
    padding-left: 0.35rem;
    overflow-anchor: none;
  }
  .paper {
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    text-align: left;
    border: 1px solid transparent;
    background: none;
    color: var(--fg);
    border-radius: 7px;
    padding: 0.3rem 0.4rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    width: 100%;
    min-width: 0;
    scroll-margin-top: 2.6rem;
  }
  .paper :global(.icon) {
    color: var(--fg-2);
  }
  .paper:hover {
    background: var(--surface);
  }
  .paper.active {
    background: var(--surface-2);
    border-color: var(--accent);
  }
  .title {
    flex: 1;
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .type {
    flex: none;
    font-size: var(--text-xs);
    line-height: 1.3;
    text-transform: uppercase;
    color: var(--fg-2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 0 0.25rem;
  }
  .none {
    color: var(--fg-2);
    font-size: var(--text-meta);
    margin: 0.2rem 0.4rem 0.4rem;
  }
</style>
