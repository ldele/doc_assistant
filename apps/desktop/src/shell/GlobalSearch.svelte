<script lang="ts">
  // The search window (docs/specs/feature-app-shell-search-collapse.md, sub-item a). A *navigation*
  // search: it takes you to a chat, to the turn of a chat that says the words, or to a paper; it
  // does NOT answer questions (that is the composer). Titles are matched from the lists App holds
  // (`results`); what the chats say is asked of the engine as the words change
  // (lib/shell/searchWindow.svelte.ts). With an empty box it lists the last searches and chats.
  //
  // The arrow keys move one mark through every group, and Enter opens the marked line. Focus stays
  // in the box: the lines are not *Tab* stops, so a button that has the focus (*Esc*, a ×) keeps
  // its own Enter.
  import { type Snippet, tick } from 'svelte'
  import type { LibraryDocument } from '../lib/core/types'
  import {
    type FoundAt,
    type SearchResults,
    type SearchRow,
    closeRows,
    insideOnly,
    markedRow,
    nextRow,
    searchLine,
    searchRows,
  } from '../lib/shell/search'
  import { askAgain, removeAllSearches, removeSearch, searchWindow } from '../lib/shell/searchWindow.svelte'
  import { shell } from '../lib/shell/shell.svelte'
  import { authorLabel } from '../lib/library/library'
  import Icon from './Icon.svelte'
  import Dialog from './Dialog.svelte'
  import InYourLibrary from './InYourLibrary.svelte'
  import { tooltip } from '../lib/shell/tooltip'

  let {
    query = $bindable(''),
    results,
    documents,
    onSelectChat,
    onSelectDoc,
    onOpenPassage,
    onClose,
  }: {
    query?: string
    results: SearchResults
    /** The library as listed, to name the documents ranked by meaning. */
    documents: LibraryDocument[]
    /** `at` names the turn to open the chat at, when the words were found inside it. */
    onSelectChat: (sessionId: string, at: FoundAt | null) => void
    onSelectDoc: (documentId: string) => void
    onOpenPassage: (chunkKey: string) => void
    onClose: () => void
  } = $props()

  const inside = $derived(
    searchWindow.inside.state === 'found' ? insideOnly(searchWindow.inside.found.chats, results.chats) : [],
  )
  // By meaning, once the engine can: the documents that match the words give way to the closest ones.
  const ready = $derived(shell.status === 'ready')
  const closest = $derived(results.mode === 'query' && searchWindow.byMeaning && ready)
  const close = $derived(
    closest && searchWindow.close.state === 'found' ? closeRows(searchWindow.close.found, documents) : [],
  )
  const docs = $derived(closest ? close.map((r) => r.doc) : results.docs)
  const again = $derived(results.mode === 'recent' ? searchWindow.recent : [])
  const rows = $derived(searchRows(again, { chats: results.chats, docs }, inside))
  const line = $derived(
    searchLine(
      results,
      searchWindow.inside,
      inside.length,
      ready,
      searchWindow.byMeaning ? { asked: searchWindow.close, shown: close.length } : null,
    ),
  )

  // The marked line, by its own name and not its place: the lists are read again while the window
  // is open, and until 2026-12-24 that put the mark back on the first line under the reader's hand.
  let marked = $state<string | null>(null)
  const active = $derived(rows[markedRow(rows, marked)]?.key ?? null)
  $effect(() => {
    void query
    marked = null
  })

  let boxEl = $state<HTMLInputElement | null>(null)
  let listEl = $state<HTMLElement | null>(null)

  function choose(row: SearchRow): void {
    if (row.kind === 'again') {
      query = row.text
      boxEl?.focus()
    } else if (row.kind === 'chat') onSelectChat(row.id, null)
    else if (row.kind === 'said') onSelectChat(row.id, row.at)
    else onSelectDoc(row.id)
  }

  function onKey(e: KeyboardEvent): void {
    // Esc is the dialog's (shell/Dialog.svelte). A press that ends a composed character (an accent,
    // a kana) is the text's.
    if (e.isComposing) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (rows.length === 0) return
      e.preventDefault()
      marked = nextRow(rows, active, e.key === 'ArrowDown' ? 1 : -1)
      void tick().then(() => listEl?.querySelector('.row.active')?.scrollIntoView({ block: 'nearest' }))
    } else if (e.key === 'Enter' && e.target === boxEl) {
      const row = rows.find((r) => r.key === active)
      if (row) {
        e.preventDefault()
        choose(row)
      }
    }
  }

  // The mouse marks a line by moving onto it. A list that scrolls under a mouse at rest (the arrow
  // keys do that) is not a move: the browser reports one, at the place the mouse already was.
  let mouse: { x: number; y: number } | null = null
  function onPointer(e: PointerEvent, key: string): void {
    const moved = mouse !== null && (mouse.x !== e.clientX || mouse.y !== e.clientY)
    mouse = { x: e.clientX, y: e.clientY }
    if (moved) marked = key
  }

  function autofocus(node: HTMLInputElement): void {
    node.focus()
  }

  // ISO → "3d ago" etc., NaN-safe. Local to the overlay (the sidebar has its own copy — a 10-line
  // formatter isn't worth a shared module).
  function relTime(iso: string): string {
    const then = new Date(iso).getTime()
    if (Number.isNaN(then)) return ''
    const secs = Math.max(0, (Date.now() - then) / 1000)
    if (secs < 60) return 'just now'
    const mins = Math.floor(secs / 60)
    if (mins < 60) return `${mins}m ago`
    const hrs = Math.floor(mins / 60)
    if (hrs < 24) return `${hrs}h ago`
    const days = Math.floor(hrs / 24)
    if (days < 7) return `${days}d ago`
    return new Date(iso).toLocaleDateString()
  }

  function chatMeta(lastAt: string, turns: number): string {
    return `${relTime(lastAt)} · ${turns.toLocaleString('en-US')} turn${turns === 1 ? '' : 's'}`
  }

  function byline(d: LibraryDocument): string {
    const a = authorLabel(d)
    const y = d.year != null ? String(d.year) : ''
    return a && y ? `${a} · ${y}` : a || y
  }

  /** An id takes no spaces, and a search has some. */
  const rowId = (key: string): string => `found-${encodeURIComponent(key)}`
  /** The turns of a chat that say it and are not quoted. */
  function restOf(matches: number, quoted: number): string {
    const n = matches - quoted
    return n > 0 ? `+${n.toLocaleString('en-US')} more turn${n === 1 ? '' : 's'} in this chat` : ''
  }
</script>

<svelte:window onkeydown={onKey} />

<!-- One line of any group: the mark, the mouse and the click are the same for all. -->
{#snippet rowOf(row: SearchRow, icon: 'message-square' | 'file-text' | 'rotate-ccw' | null, tip: string, body: Snippet)}
  <button
    id={rowId(row.key)}
    class="row"
    class:active={active === row.key}
    class:quote={row.kind === 'said'}
    role="option"
    aria-selected={active === row.key}
    tabindex="-1"
    onpointermove={(e) => onPointer(e, row.key)}
    onclick={() => choose(row)}
    type="button"
    use:tooltip={tip}
  >
    {#if icon}<span class="rowicon"><Icon name={icon} size={15} /></span>{/if}
    <span class="rowtext">{@render body()}</span>
  </button>
{/snippet}

<Dialog
  label="Search chats and documents"
  width="48rem"
  height="min(76vh, 560px)"
  top
  padding="var(--space-3)"
  {onClose}
>
  <div class="searchrow">
    <Icon name="search" size={16} />
    <input
      use:autofocus
      bind:this={boxEl}
      bind:value={query}
      placeholder="Search chats and documents"
      aria-label="Search chats and documents"
      role="combobox"
      aria-expanded={rows.length > 0}
      aria-controls="found-list"
      aria-activedescendant={active === null ? undefined : rowId(active)}
      autocomplete="off"
    />
    {#if query}
      <button class="clearq" onclick={() => { query = ''; boxEl?.focus() }} aria-label="Clear search" type="button" use:tooltip={'Empty the search'}>
        <Icon name="x" size={14} />
      </button>
    {/if}
    <button class="closebtn" onclick={onClose} aria-label="Close search" type="button" use:tooltip={'Close the search (Esc)'}>Esc</button>
  </div>

  {#if line}
    <div class="foundline">
      <p role="status">{line}</p>
      {#if searchWindow.inside.state === 'failed' || searchWindow.close.state === 'failed'}
        <button class="btn btn-quiet" onclick={askAgain} type="button" use:tooltip={'Search again for what failed'}>Try again</button>
      {/if}
      <button
        class="btn btn-quiet meaning"
        aria-pressed={searchWindow.byMeaning}
        onclick={() => { searchWindow.byMeaning = !searchWindow.byMeaning; boxEl?.focus() }}
        type="button"
        use:tooltip={searchWindow.byMeaning
          ? 'Go back to the documents whose title, authors or keywords hold these words'
          : 'List the documents whose text is closest in meaning, even without these words'}
      >
        By meaning
      </button>
    </div>
  {/if}

  <InYourLibrary {query} onOpenDocument={onSelectDoc} {onOpenPassage} />

  <!-- One group after another. A group is a heading and its lines; the lines are `rows`, so a new
       group adds its kind to `searchRows` and the arrow keys reach it. A row that is not a result
       (a check, a hint) goes here, above the list. -->
  <div class="results" id="found-list" role="listbox" aria-label="Search results" bind:this={listEl}>
    {#if rows.length === 0 && searchWindow.inside.state !== 'looking' && searchWindow.close.state !== 'looking'}
      <p class="empty">
        {#if query.trim() === ''}
          Type to search your chats and documents.
        {:else}
          No chats match “{query.trim()}”, and no documents by name.
        {/if}
      </p>
    {/if}

    {#if again.length > 0}
      <div class="grouprow">
        <p class="grouphead">Recent searches</p>
        <button class="btn btn-quiet" onclick={() => { removeAllSearches(); boxEl?.focus() }} type="button" use:tooltip={'Remove every search from this list'}>Remove all</button>
      </div>
      {#each rows as row (row.key)}
        {#if row.kind === 'again'}
          <div class="againrow">
            {#snippet body()}<span class="rowtitle">{row.text}</span>{/snippet}
            {@render rowOf(row, 'rotate-ccw', 'Search for this again', body)}
            <button class="clearq" onclick={() => { removeSearch(row.text); boxEl?.focus() }} aria-label="Remove “{row.text}”" type="button" use:tooltip={'Remove this search from the list'}>
              <Icon name="x" size={14} />
            </button>
          </div>
        {/if}
      {/each}
    {/if}

    {#if results.chats.length > 0}
      <p class="grouphead">{results.mode === 'recent' ? 'Recent chats' : 'Chats'}</p>
      {#each results.chats as c (c.session_id)}
        {#snippet body()}
          <span class="rowtitle">{c.title}</span>
          <span class="rowmeta">{chatMeta(c.last_at, c.turn_count)}</span>
        {/snippet}
        {@render rowOf({ kind: 'chat', key: `chat:${c.session_id}`, id: c.session_id }, 'message-square', 'Open this chat', body)}
      {/each}
      {#if results.mode === 'query' && results.chatsTotal > results.chats.length}
        <p class="more">+{(results.chatsTotal - results.chats.length).toLocaleString('en-US')} more — keep typing</p>
      {/if}
    {/if}

    {#if docs.length > 0}
      <p class="grouphead">{closest ? 'Documents, closest in meaning first' : 'Documents'}</p>
      {#each docs as d, i (d.id)}
        {#snippet body()}
          <span class="rowtitle">{d.title ?? d.filename}</span>
          {#if byline(d)}<span class="rowmeta">{byline(d)}</span>{/if}
          {#if closest}<span class="said">{close[i]?.passage}</span>{/if}
        {/snippet}
        {@render rowOf({ kind: 'doc', key: `doc:${d.id}`, id: d.id }, 'file-text', 'Open this document in the Library', body)}
      {/each}
      {#if !closest && results.docsTotal > results.docs.length}
        <p class="more">+{(results.docsTotal - results.docs.length).toLocaleString('en-US')} more — keep typing</p>
      {/if}
    {/if}

    {#if inside.length > 0}
      <p class="grouphead">Inside chats</p>
      {#each inside as h (h.session_id)}
        <div class="chathead">
          <span class="rowicon"><Icon name="message-square" size={15} /></span>
          <span class="rowtext">
            <span class="rowtitle">{h.title}</span>
            <span class="rowmeta">{chatMeta(h.last_at, h.turn_count)}</span>
          </span>
        </div>
        {#each h.excerpts as x (x.record_id)}
          {#snippet body()}
            <span class="said"><span class="who">{x.where === 'question' ? 'You' : 'Answer'}</span>{x.before}<mark>{x.match}</mark>{x.after}</span>
          {/snippet}
          {@render rowOf({ kind: 'said', key: `said:${x.record_id}`, id: h.session_id, at: { recordId: x.record_id, where: x.where, match: x.match } }, null, 'Open the chat at this turn', body)}
        {/each}
        {#if restOf(h.matches, h.excerpts.length)}<p class="more">{restOf(h.matches, h.excerpts.length)}</p>{/if}
      {/each}
      {#if searchWindow.inside.state === 'found' && searchWindow.inside.found.more}
        <p class="more">Older chats say it too — keep typing</p>
      {/if}
    {/if}
  </div>
</Dialog>

<style>
  /* Modal shell — same tokens as FilterByKeyword (scrim + centred dialog). */
  .searchrow {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.6rem;
    border: 1px solid var(--field-border);
    border-radius: 9px;
    background: var(--bg);
    color: var(--fg-2);
    flex: none;
  }
  .searchrow:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 22%, transparent);
  }
  .searchrow input {
    font: inherit;
    font-size: var(--text-lg);
    border: none;
    background: none;
    color: var(--fg);
    width: 100%;
    min-width: 0;
    outline: none;
  }
  .clearq {
    display: inline-flex;
    border: none;
    background: none;
    color: var(--fg-2);
    cursor: pointer;
    padding: 0;
    flex: none;
  }
  .clearq:hover {
    color: var(--fg);
  }
  .closebtn {
    font: inherit;
    font-size: var(--text-xs);
    letter-spacing: 0.03em;
    color: var(--fg-2);
    background: var(--surface-2);
    border: 1px solid var(--control-border);
    border-radius: 6px;
    padding: 0.15rem 0.4rem;
    cursor: pointer;
    flex: none;
  }
  .closebtn:hover {
    color: var(--fg);
  }
  .results {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
    padding-right: 0.15rem;
  }
  .grouphead {
    align-self: flex-start;
    font-size: var(--text-xs);
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--fg-2);
    margin: 0.5rem 0.2rem 0.15rem;
  }
  .results .grouphead:first-child {
    margin-top: 0.15rem;
  }
  .row {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    width: 100%;
    text-align: left;
    font: inherit;
    cursor: pointer;
    border: 1px solid transparent;
    background: none;
    color: var(--fg);
    border-radius: 8px;
    padding: 0.4rem 0.5rem;
  }
  /* Highlight is keyboard/hover-driven (no :hover rule — the shared `active` state owns it, so the
     mouse and arrow keys can't disagree about which row is selected). */
  .row.active {
    background: var(--surface-2);
    border-color: var(--border);
  }
  .rowicon {
    color: var(--accent);
    display: inline-flex;
    padding-top: 0.1rem;
    flex: none;
  }
  .rowtext {
    display: flex;
    flex-direction: column;
    min-width: 0;
    gap: 0.1rem;
  }
  .rowtitle {
    font-size: var(--text-md);
    line-height: 1.3;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .rowmeta {
    font-size: var(--text-xs);
    color: var(--fg-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .foundline p {
    margin: 0;
  }
  .meaning {
    margin-left: auto;
  }
  .foundline {
    margin: 0 0.2rem;
    min-height: 1.7rem;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.2rem 0.5rem;
    flex: none;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .grouprow {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
  }
  .againrow {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    padding-right: 0.4rem;
  }
  .againrow .row {
    flex: 1;
    min-width: 0;
  }
  .againrow .clearq {
    padding: 0.35rem;
  }
  .chathead {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.4rem 0.5rem 0.1rem;
  }
  /* A quoted turn, under its chat's name: it starts where the name does. */
  .row.quote {
    padding: 0.25rem 0.5rem;
    margin-left: 1.6rem;
    width: auto;
  }
  .said {
    font-size: var(--text-sm);
    line-height: 1.45;
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    overflow: hidden;
    overflow-wrap: anywhere;
  }
  .said mark {
    background: var(--mark-bg);
    color: inherit;
    border-radius: 2px;
  }
  .who {
    color: var(--fg-2);
    font-size: var(--text-xs);
    margin-right: 0.45rem;
  }
  .more {
    font-size: var(--text-xs);
    color: var(--fg-2);
    margin: 0.15rem 0.2rem 0.2rem 2.1rem;
  }
  .empty {
    color: var(--fg-2);
    font-size: var(--text-md);
    padding: 1rem 0.5rem;
    text-align: center;
    line-height: 1.4;
  }
</style>
