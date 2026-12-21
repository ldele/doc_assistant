<script lang="ts">
  // Inventory grid for the library main pane (feature-library-redesign.md, L4 Phase A,
  // Decision 2). Given the active collection's documents, renders them as a 2-D tile grid
  // (the "video-game inventory") or as list rows per the persisted view preference. Dumb by
  // design: no filtering here — App owns collection + search. Per-tile ⋯ menu (ADR-013):
  // Edit metadata / Reveal in file explorer / Add to folder… / Delete, mirroring the conversation
  // ⋯ menu in Sidebar. The menu is the door to those dialogs, so it opens them through
  // `documents.svelte.ts` and `folders.svelte.ts` (ADR-064 choice 5).
  //
  // Only the tiles near the view are drawn (`virtual.ts`, the interface review's item 7): drawing
  // all of them froze the window for 2 s on every opening at 10,000 documents. Every tile and row is
  // one height, so the scroll position says which are on screen; padding stands for the rest.
  import { tick, untrack } from 'svelte'
  import { gridStep, listWindow, scrollToShow } from '../../lib/library/virtual'
  import type { LibraryDocument } from '../../lib/core/types'
  import { authorLabel, docLabel, metaLine, orderedUnits } from '../../lib/library/library'
  import { openDeleteDocument, openEditMetadata, revealDoc } from '../../lib/library/documents.svelte'
  import { openManageFoldersForDoc } from '../../lib/library/folders.svelte'
  import Icon from '../../shell/Icon.svelte'
  import { isSelectClick } from '../../lib/shell/selection'
  import { tooltip } from '../../lib/shell/tooltip'
  import { menuKeys } from '../../lib/shell/menu'

  let {
    documents,
    view,
    activeKeywords = [],
    keywordsOf = (d) => d.keywords,
    selectMode = false,
    selectedIds = [],
    returnedId = null,
    scroller = null,
    onPick,
    onOpenDocument,
  }: {
    documents: LibraryDocument[]
    view: 'grid' | 'list'
    activeKeywords?: string[]
    // Select mode (batch add-to-folder): tile clicks pick instead of opening the document; the ⋯
    // menu hides. The selection is `documents.svelte.ts`'s, passed in by Library. A Shift- or
    // Ctrl/Cmd-click picks outside select mode too, which is how select mode starts (ROADMAP 80).
    selectMode?: boolean
    selectedIds?: string[]
    // Tag families (PR-2.6): collapse a document's raw keywords into display **units**, so a
    // family renders as its single canonical chip. Defaults to the raw list, which is what keeps
    // the no-families path byte-identical — App passes `familyUnitsOf(familyCanonicalMap(...))`.
    keywordsOf?: (d: LibraryDocument) => string[]
    /** The document just read: its tile is marked for a moment. */
    returnedId?: string | null
    /** The element that scrolls the list, whose position says which tiles to draw. */
    scroller?: HTMLElement | null
    /** A click that selects: `shift` asks for the range from the last pick (`selection.ts`). */
    onPick: (id: string, shift: boolean) => void
    onOpenDocument: (id: string) => void
  } = $props()

  const CHIP_CAP = 6 // chips shown before "+N" — enough to fill the reserved two-line keyword row

  // --- What is drawn: the slice near the view, measured from what was drawn last.
  let outer = $state<HTMLElement | null>(null)
  let inner = $state<HTMLElement | null>(null)
  let columns = $state(1)
  let pitch = $state<number | null>(null)
  let viewTop = $state(0)
  let viewHeight = $state(0)
  const cols = $derived(view === 'grid' ? columns : 1)
  // A screen drawn above and below the view, so a fast scroll or a Tab finds the next tile there.
  const win = $derived(listWindow(documents.length, cols, pitch, viewTop, viewHeight, viewHeight || 800))
  const shown = $derived(documents.slice(win.start, win.end))

  /** The list's top in the scroller's content coordinates: the same at any scroll position. */
  function listTop(): number {
    if (!outer || !scroller) return 0
    return outer.getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop
  }
  function readView(): void {
    if (!scroller) return
    viewTop = scroller.scrollTop - listTop()
    viewHeight = scroller.clientHeight
  }
  // The column count the grid settled on, and one row's height with its gap, from the drawn rows.
  function readLayout(): void {
    if (!inner) return
    const cs = getComputedStyle(inner)
    const settled = view === 'grid' ? cs.gridTemplateColumns.split(' ').filter(Boolean).length || 1 : 1
    if (settled !== columns) columns = settled
    const rows = Math.ceil((win.end - win.start) / settled)
    if (rows < 1) return
    const gap = parseFloat(cs.rowGap) || 0
    const pad = (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0)
    const measured = (inner.clientHeight - pad + gap) / rows
    if (measured > 0 && (pitch === null || Math.abs(measured - pitch) > 0.5)) pitch = measured
  }
  $effect(() => {
    const s = scroller
    if (!s) return
    // Read at once, not on the next animation frame: scroll events already come once a frame,
    // and a frame never comes to a window in the background, whose list then stopped following.
    const onScroll = (): void => readView()
    const sizes = new ResizeObserver(() => {
      readView()
      readLayout()
    })
    s.addEventListener('scroll', onScroll, { passive: true })
    sizes.observe(s)
    if (inner) sizes.observe(inner)
    untrack(readView)
    return () => {
      s.removeEventListener('scroll', onScroll)
      sizes.disconnect()
    }
  })
  // After each draw: what was drawn says how tall a row is.
  $effect(() => {
    void shown
    void inner
    untrack(readLayout)
  })

  /**
   * Bring a document's tile into the drawn part, scrolled to the nearest edge. False when the
   * document is not in this list or no row has been measured yet: the caller tries a frame later.
   */
  export function reveal(id: string): boolean {
    const i = documents.findIndex((d) => d.id === id)
    if (i < 0 || pitch === null || !scroller) return false
    if (i >= win.start && i < win.end) return true
    const to = scrollToShow(i, cols, pitch, viewTop, viewHeight)
    if (to !== null) scroller.scrollTop = to + listTop()
    readView()
    return true
  }

  // NULL metadata is omitted, never shown blank (L1's honest-empty rule).
  function addedShort(iso: string | null): string | null {
    if (!iso) return null
    const t = new Date(iso)
    return Number.isNaN(t.getTime()) ? null : t.toLocaleDateString()
  }

  // The byline: authors and the *publication* year (distinct from the ingestion date below).
  function byline(d: LibraryDocument): string {
    const a = authorLabel(d)
    const y = d.year != null ? String(d.year) : ''
    return a && y ? `${a} · ${y}` : a || y
  }

  // A tile's chips, as display units with the selected ones floated to the front so the reason a
  // doc is here stays visible even past the "+N" cap. Both halves must speak *units*: a family
  // selection holds the canonical while the raw keywords hold the member forms, so matching on raw
  // keywords highlighted nothing (D6). Ordering lives in `library.ts` so it is testable.
  function tileUnits(d: LibraryDocument): string[] {
    return orderedUnits(keywordsOf(d), activeKeywords)
  }

  // A single floating ⋯ menu (position:fixed, so the scrolling main pane can't clip it),
  // flipped up when near the viewport bottom. Mirrors Sidebar's conversation menu.
  let openMenuFor = $state<string | null>(null)
  let menuPos = $state<{ x: number; y: number }>({ x: 0, y: 0 })
  const menuDoc = $derived(
    openMenuFor ? (documents.find((d) => d.id === openMenuFor) ?? null) : null,
  )
  function openMenu(id: string, ev: MouseEvent): void {
    ev.stopPropagation()
    if (openMenuFor === id) {
      closeMenu()
      return
    }
    openMenuAt(id, ev.currentTarget as HTMLElement)
  }
  function openMenuAt(id: string, anchor: HTMLElement): void {
    const r = anchor.getBoundingClientRect()
    // Height is hardcoded here — bump both numbers whenever a menu item is added or removed.
    const flip = r.bottom + 128 > window.innerHeight
    menuPos = { x: Math.max(8, r.right - 196), y: flip ? Math.max(8, r.top - 120) : r.bottom + 4 }
    openMenuFor = id
  }
  function closeMenu(): void {
    openMenuFor = null
  }
  // Keys on a document (interface review item 10): arrows move to the next one, a row at a time
  // up and down in the grid; the drawn part follows, since the list draws only what is near the
  // view. Shift+F10 or the menu key opens its ⋯ menu.
  async function onBodyKey(id: string, e: KeyboardEvent): Promise<void> {
    const body = e.currentTarget as HTMLElement
    if (e.key === 'ContextMenu' || (e.shiftKey && e.key === 'F10')) {
      if (selectMode) return
      e.preventDefault()
      const act = body.parentElement?.querySelector<HTMLElement>('.tileact, .rowact')
      openMenuAt(id, act ?? body)
      return
    }
    if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return
    const to = gridStep(documents.findIndex((d) => d.id === id), documents.length, cols, e.key)
    if (to === null) return
    e.preventDefault()
    const next = documents[to].id
    reveal(next)
    await tick()
    const target = outer?.querySelector<HTMLElement>(`[data-doc="${CSS.escape(next)}"]`)
    if (target) target.focus()
    else requestAnimationFrame(() => outer?.querySelector<HTMLElement>(`[data-doc="${CSS.escape(next)}"]`)?.focus())
  }
  // One handler for a tile and a row: in select mode every click picks; outside it, a plain click
  // opens the document and a Shift- or Ctrl/Cmd-click picks (and so starts select mode).
  function onBodyClick(id: string, e: MouseEvent): void {
    if (selectMode || isSelectClick(e)) onPick(id, e.shiftKey)
    else onOpenDocument(id)
  }
  // Shift-click would otherwise also drag a text selection across the tiles it ranges over.
  function noTextSelect(e: MouseEvent): void {
    if (e.shiftKey) e.preventDefault()
  }
  function menuEdit(): void {
    if (menuDoc) openEditMetadata(menuDoc.id)
    closeMenu()
  }
  function menuReveal(): void {
    if (menuDoc) void revealDoc(menuDoc.id)
    closeMenu()
  }
  function menuAddToFolder(): void {
    if (menuDoc) openManageFoldersForDoc(menuDoc.id)
    closeMenu()
  }
  function menuDelete(): void {
    if (menuDoc) openDeleteDocument(menuDoc.id)
    closeMenu()
  }
  // Close on Esc or any scroll/wheel (the fixed menu would otherwise detach from its tile).
  $effect(() => {
    if (openMenuFor === null) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeMenu()
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('wheel', closeMenu, { passive: true })
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('wheel', closeMenu)
    }
  })
</script>

{#if view === 'grid'}
  <div class="vlist" bind:this={outer} style:padding-top="{win.padTop}px" style:padding-bottom="{win.padBottom}px">
  <div class="grid" bind:this={inner}>
    {#each shown as d (d.id)}
      {@const units = tileUnits(d)}
      {@const isSel = selectMode && selectedIds.includes(d.id)}
      <div class="tile" class:menuopen={openMenuFor === d.id}>
        <button
          class="tilebody"
          class:selected={isSel}
          class:returned={returnedId === d.id}
          data-doc={d.id}
          onmousedown={noTextSelect}
          onclick={(e) => onBodyClick(d.id, e)}
          onkeydown={(e) => onBodyKey(d.id, e)}
          type="button"
          use:tooltip={selectMode ? `${isSel ? 'Deselect' : 'Select'} ${d.filename}` : `Open ${d.filename}`}
          aria-label={docLabel(d)}
          aria-pressed={selectMode ? isSel : undefined}
        >
          <span class="tilehead">
            {#if selectMode}
              <span class="selbox" class:on={isSel} aria-hidden="true">
                {#if isSel}<Icon name="check" size={11} />{/if}
              </span>
            {/if}
            <span class="docmark"><Icon name="file-text" size={16} /></span>
            <span class="fmt">{d.format}</span>
            {#if d.customized}<span class="editmark" title="Edited metadata"></span>{/if}
          </span>
          <span class="name">{d.title ?? d.filename}</span>
          <!-- Byline reserved even when empty so every tile aligns the rows below it. -->
          <span class="byline">{byline(d)}</span>
          <span class="meta">
            {#if d.page_count != null}<span>{d.page_count} pages</span>{/if}
            {#if d.chunk_count != null}<span>{d.chunk_count.toLocaleString('en-US')} passages</span>{/if}
            {#if addedShort(d.added_at)}<span>Added {addedShort(d.added_at)}</span>{/if}
          </span>
          <!-- Keyword row: always reserves two lines (below), so tiles are a uniform height even
               with no keywords. Unkeyed each — a doc's raw array may repeat a string, and the
               `+N` count is over *units*, so collapsing a family frees the tile's chip budget
               instead of spending it on duplicate forms of one concept (PR-2.6). -->
          <span class="kws">
            {#each units.slice(0, CHIP_CAP) as k}
              <span class="kw" class:active={activeKeywords.includes(k)}>{k}</span>
            {/each}
            {#if units.length > CHIP_CAP}
              <span class="kw more" title={units.slice(CHIP_CAP).join(', ')}
                >+{units.length - CHIP_CAP}</span
              >
            {/if}
          </span>
        </button>
        {#if !selectMode}
          <button
            class="tileact"
            use:tooltip={'Edit metadata, show the file, add to a folder or delete'}
            aria-label="Document options"
            aria-haspopup="menu"
            onclick={(e) => openMenu(d.id, e)}
            type="button"><Icon name="ellipsis" size={15} /></button
          >
        {/if}
      </div>
    {/each}
  </div>
  </div>
{:else}
  <div class="vlist" bind:this={outer} style:padding-top="{win.padTop}px" style:padding-bottom="{win.padBottom}px">
  <div class="rows" bind:this={inner}>
    {#each shown as d (d.id)}
      {@const isSel = selectMode && selectedIds.includes(d.id)}
      <div class="row" class:menuopen={openMenuFor === d.id}>
        <button
          class="rowbody"
          class:selected={isSel}
          class:returned={returnedId === d.id}
          data-doc={d.id}
          class:selmode={selectMode}
          onmousedown={noTextSelect}
          onclick={(e) => onBodyClick(d.id, e)}
          onkeydown={(e) => onBodyKey(d.id, e)}
          type="button"
          use:tooltip={selectMode ? `${isSel ? 'Deselect' : 'Select'} ${d.filename}` : `Open ${d.filename}`}
          aria-label={docLabel(d)}
          aria-pressed={selectMode ? isSel : undefined}
        >
          {#if selectMode}
            <span class="selbox rowsel" class:on={isSel} aria-hidden="true">
              {#if isSel}<Icon name="check" size={11} />{/if}
            </span>
          {/if}
          <span class="name"
            >{d.title ?? d.filename}{#if d.customized}<span
                class="editmark inline"
                title="Edited metadata"
              ></span>{/if}</span
          >
          <span class="rowmeta">
            {#if authorLabel(d)}<span class="rowauthor">{authorLabel(d)}</span>{/if}
            <span
              >{metaLine([
                d.format,
                d.year != null && String(d.year),
                d.page_count != null && `${d.page_count.toLocaleString('en-US')} pages`,
                d.chunk_count != null && `${d.chunk_count.toLocaleString('en-US')} passages`,
                addedShort(d.added_at) && `Added ${addedShort(d.added_at)}`,
              ])}</span
            >
          </span>
        </button>
        {#if !selectMode}
          <button
            class="rowact"
            use:tooltip={'Edit metadata, show the file, add to a folder or delete'}
            aria-label="Document options"
            aria-haspopup="menu"
            onclick={(e) => openMenu(d.id, e)}
            type="button"><Icon name="ellipsis" size={14} /></button
          >
        {/if}
      </div>
    {/each}
  </div>
  </div>
{/if}

{#if openMenuFor && menuDoc}
  <div class="menu-backdrop" onclick={closeMenu} role="presentation"></div>
  <div class="menu" style="left: {menuPos.x}px; top: {menuPos.y}px" role="menu" use:menuKeys={closeMenu}>
    <button class="menuitem" role="menuitem" onclick={menuEdit} type="button" use:tooltip={'Change the title, authors or year shown for this document'}>
      <Icon name="pencil" size={14} /> Edit metadata
    </button>
    <button class="menuitem" role="menuitem" onclick={menuReveal} type="button" use:tooltip={'Show the file in its folder on this computer'}>
      <Icon name="folder" size={14} /> Reveal in file explorer
    </button>
    <button class="menuitem" role="menuitem" onclick={menuAddToFolder} type="button" use:tooltip={'Put this document in one of your folders'}>
      <Icon name="library" size={14} /> Add to folder…
    </button>
    <div class="menusep"></div>
    <button class="menuitem danger" role="menuitem" onclick={menuDelete} type="button" use:tooltip={'Take this document out of the library, after you confirm'}>
      <Icon name="trash-2" size={14} /> Delete…
    </button>
  </div>
{/if}

<style>
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: var(--space-3);
    padding: var(--space-2) 0;
  }
  /* The tile is a container (a <button> can't nest the ⋯ <button>): a full-card body button
     plus an absolutely-positioned ⋯ action revealed on hover. */
  .tile {
    position: relative;
    min-width: 0;
  }
  .tilebody {
    font: inherit;
    cursor: pointer;
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    width: 100%;
    min-width: 0;
    /* Every row below is a reserved fixed height (title 2 lines, byline 1, meta 1, keywords 2),
       so all tiles are a uniform height regardless of how much metadata each doc has. */
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    color: var(--fg);
    padding: 0.6rem 0.65rem;
  }
  .tilebody:hover,
  .tile.menuopen .tilebody {
    border-color: var(--accent);
    box-shadow: var(--shadow-1);
  }
  /* Select mode (batch add-to-folder): a checkbox-style indicator, accent ring when picked. */
  .tilebody.selected,
  .rowbody.selected {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent);
  }
  /* The document just read, on the way back to its list. An outline, so nothing moves, and inside
     the tile, because the list clips what passes its edge; it fades on its own, and with reduced motion it stays until the mark is taken away. */
  .returned {
    outline: 2px solid var(--accent);
    outline-offset: -2px;
    animation: fade-mark 1.6s ease-in forwards;
  }
  @keyframes fade-mark {
    60% {
      outline-color: var(--accent);
    }
    to {
      outline-color: transparent;
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .returned {
      animation: none;
    }
  }
  .selbox {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border: 1.5px solid var(--border);
    border-radius: 4px;
    background: var(--bg);
    color: var(--accent-fg);
    flex: none;
  }
  .selbox.on {
    background: var(--accent);
    border-color: var(--accent);
  }
  .rowsel {
    position: absolute;
    left: 0.55rem;
    top: 50%;
    transform: translateY(-50%);
  }
  .rowbody.selmode {
    padding-left: 2.1rem;
  }
  .tilehead {
    display: flex;
    align-items: center;
    gap: 0.4rem;
  }
  .docmark {
    color: var(--accent);
    display: inline-flex;
  }
  .fmt {
    font-size: 0.64rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--fg-2);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 0.06rem 0.32rem;
    background: var(--surface-2);
    flex: none;
  }
  /* "Edited" indicator — a small accent dot when a user override is in force (d.customized). */
  .editmark {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    flex: none;
  }
  .editmark.inline {
    display: inline-block;
    margin-left: 0.35rem;
    vertical-align: middle;
  }
  .name {
    font-size: var(--text-sm);
    line-height: 1.35;
    overflow-wrap: anywhere;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    /* Reserve two lines so single- and double-line titles align what follows. */
    min-height: 2.7em;
  }
  /* Byline (author · publication year) — reserved even when empty so the rows below always align. */
  .byline {
    font-size: 0.72rem;
    color: var(--fg-2);
    min-height: 1.2em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .meta {
    font-size: 0.68rem;
    color: var(--fg-2);
    display: flex;
    flex-wrap: wrap;
    gap: 0.15rem 0.45rem;
    min-height: 1.1em;
  }
  /* Keyword row — always reserves exactly two lines and clips beyond, so a doc with few (or no)
     keywords is the same height as one with many. */
  .kws {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    min-height: 2.5em;
    max-height: 2.5em;
    overflow: hidden;
    align-content: flex-start;
  }
  /* Grey, so the title is what the eye finds first (interface review item 8, 2026-12-21): the
     lavender tags out-drew the titles and read 3.9:1 in the light theme. --fg-2 on --surface-2 is
     4.9:1 there and 5.4:1 in the dark one (theme-contrast.test.ts). */
  .kw {
    font-size: 0.64rem;
    color: var(--fg-2);
    background: var(--surface-2);
    border-radius: 5px;
    padding: 0.05rem 0.35rem;
    max-width: 100%;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kw.more {
    flex: none;
  }
  /* The active keyword filter — surfaced first + filled so the reason a doc is listed is obvious. */
  .kw.active {
    color: var(--accent-fg);
    background: var(--accent);
    font-weight: 600;
  }
  /* The ⋯ action: hidden until the tile is hovered, its menu is open, or a key has put the focus
     on the tile (interface review item 10; `:focus-visible`, which a click does not set, so the
     mouse sees no change). Shift+F10 or the menu key opens it from the tile too. Hidden by
     transparency, not `display: none`, so Tab can still land on it from the tile. */
  .tileact,
  .rowact {
    position: absolute;
    display: inline-flex;
    opacity: 0;
    pointer-events: none;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    min-height: 24px;
    padding: 0.15rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    color: var(--fg-2);
    cursor: pointer;
  }
  .tileact {
    top: 6px;
    right: 6px;
  }
  .tileact:hover,
  .rowact:hover {
    color: var(--fg);
    border-color: var(--accent);
  }
  .tile:hover .tileact,
  .tile:has(:focus-visible) .tileact,
  .tile.menuopen .tileact,
  .row:hover .rowact,
  .row:has(:focus-visible) .rowact,
  .row.menuopen .rowact {
    opacity: 1;
    pointer-events: auto;
  }
  /* List view — the stacked title+meta row idiom the old rail used. */
  .rows {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    padding: var(--space-2) 0;
  }
  .row {
    position: relative;
    min-width: 0;
  }
  .rowbody {
    font: inherit;
    cursor: pointer;
    text-align: left;
    border: 1px solid transparent;
    background: none;
    color: var(--fg);
    border-radius: 8px;
    padding: 0.45rem 0.55rem;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    width: 100%;
    min-width: 0;
  }
  .rowbody:hover,
  .row.menuopen .rowbody {
    background: var(--surface);
  }
  .row .name {
    display: block;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: 0.85rem;
    min-height: 0;
  }
  .rowmeta {
    font-size: 0.7rem;
    color: var(--fg-2);
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
  }
  .rowauthor {
    color: var(--fg);
  }
  .rowact {
    top: 50%;
    right: 6px;
    transform: translateY(-50%);
  }
  /* The floating ⋯ menu — mirrors Sidebar's conversation menu. */
  .menu-backdrop {
    position: fixed;
    inset: 0;
    z-index: 30;
  }
  .menu {
    position: fixed;
    z-index: 31;
    min-width: 190px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: var(--shadow-2);
    padding: 0.25rem;
  }
  .menuitem {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    width: 100%;
    padding: 0.4rem 0.55rem;
    border: none;
    background: none;
    color: var(--fg);
    border-radius: 6px;
    cursor: pointer;
    font: inherit;
    font-size: 0.82rem;
    text-align: left;
  }
  .menuitem:hover {
    background: var(--surface-2);
  }
  /* Allow-listed (ui-rules.allow.ts): a menu row, not a button bar (the WAI-ARIA menu pattern keeps
     its rows' look). Red names the act; *Delete this document?* follows. */
  .menuitem.danger {
    color: var(--danger);
  }
  .menusep {
    height: 1px;
    background: var(--border);
    margin: 0.25rem 0.35rem;
  }
</style>
