<script lang="ts">
  // Left-rail frame (feature-conversation-history.md, Decisions 7, 8; library nav tree by
  // feature-library-redesign.md, L4 Phase A). Persistent column on desktop; an off-canvas drawer
  // under 720px. Depending on `mode` it holds the chat rail (Chat history, a snippet App composes
  // from `screens/chat/ChatHistory.svelte`), the library navigation tree (All documents → Folders
  // → Types → Added; a folder unfolds to its documents, ROADMAP 133), or the graph rail (the concept
  // index, App-composed too, with the Taxonomy footer). The library tree stays here, not in
  // `screens/library/`: its styles are this frame's tree rows and filter box (ADR-064 choice 6).
  import { type Snippet, tick } from 'svelte'
  import type { LibraryDocument, LibraryFolder } from '../lib/core/types'
  import {
    type LibraryCollection,
    DATE_BUCKET_LABELS,
    collectionLabel,
    dateGroups,
    docLabel,
    docsFor,
    folderNameMap,
    sameCollection,
    sortDocs,
    typeGroups,
  } from '../lib/library/library'
  import { openManageFolders } from '../lib/library/folders.svelte'
  import { folderRows, isUnfolded } from '../lib/library/folderTree'
  import { folderTree, pressFolderArrow } from '../lib/library/folderTree.svelte'
  import { looksCount } from '../lib/library/needsALook.svelte'
  import { libPrefs } from '../lib/library/prefs.svelte'
  import Icon from './Icon.svelte'
  import { tooltip } from '../lib/shell/tooltip'

  let {
    mode,
    documents,
    folders,
    libraryCollection,
    libraryQuery = $bindable(''),
    paperId = null,
    librarySearch = null,
    onSearchKey,
    open = false,
    chatRail = null,
    graphRail = null,
    onSelectCollection,
    onOpenPaper,
    onOpenTaxonomy,
    onClose,
  }: {
    mode: 'chat' | 'library' | 'graph'
    documents: LibraryDocument[]
    folders: LibraryFolder[]
    libraryCollection: LibraryCollection
    libraryQuery?: string
    /** The open paper, if any: the box searches it and the other papers, instead of narrowing the
     *  list, and its row is marked in the unfolded folders. */
    paperId?: string | null
    /** What was found, App-composed (`screens/library/SearchResults.svelte`); it takes the tree's
     *  place while there are words. */
    librarySearch?: Snippet | null
    /** A key pressed in the box; true when the results took it. */
    onSearchKey?: (e: KeyboardEvent) => boolean
    open?: boolean
    chatRail?: Snippet | null
    graphRail?: Snippet | null
    onSelectCollection: (c: LibraryCollection) => void
    /** A paper's row under a folder was pressed. */
    onOpenPaper: (folderId: string, id: string) => void
    /** Opens Taxonomy; `null` unless it has fields, which hides its row (interface review item 9). */
    onOpenTaxonomy: (() => void) | null
    onClose?: () => void
  } = $props()

  // Library nav-tree groups (L4 Decision 3), computed client-side from the payload. Types/Added
  // render only with ≥2 entries (Decision 3a — a one-option filter is noise). Keywords are no
  // longer a nav group — they moved to the main-pane facet bar as a multi-select filter.
  // Folders are the exception: they come from the API as a prop, because a folder derived from
  // the document payload could never appear while empty (ADR-025 F1, spec D3).
  const types = $derived(typeGroups(documents))
  const dates = $derived(dateGroups(documents, new Date()))
  const folderNames = $derived(folderNameMap(folders))
  const lookCount = $derived(looksCount())
  const paperOpen = $derived(paperId !== null)

  // The unfolded folders and their documents, in the list's order. Sorted apart from the rows, so
  // going from paper to paper sorts nothing again: the ids are one string, which stays the same.
  const from = $derived(paperOpen ? folderTree.from : null)
  const unfolded = $derived(folders.filter((f) => isUnfolded(folderTree.hand, f.id, from)).map((f) => f.id).join(' '))
  const inFolder = $derived(
    new Map(
      unfolded.split(' ').filter(Boolean).map((id) => [
        id,
        sortDocs(docsFor(documents, { kind: 'folder', value: id }, new Date()), libPrefs.sort),
      ]),
    ),
  )

  // The open paper's row is brought into view, once per paper: its folder may be far down the list.
  let tree = $state<HTMLElement | null>(null)
  $effect(() => {
    if (paperId !== null) void showPaper()
  })
  async function showPaper(): Promise<void> {
    await tick()
    tree?.querySelector('.paper[aria-current]')?.scrollIntoView({ block: 'nearest' })
  }

  // The rows of a large folder move when one is pressed; the keyboard stays on the pressed paper.
  async function openPaper(folderId: string, id: string): Promise<void> {
    onOpenPaper(folderId, id)
    await tick()
    tree?.querySelector<HTMLElement>(`[data-folder="${CSS.escape(folderId)}"] .paper[aria-current]`)?.focus()
  }

  const searching = $derived(paperOpen && librarySearch !== null && libraryQuery.trim() !== '')
  const placeholder = $derived(
    paperOpen
      ? 'Search this paper and others…'
      : libraryCollection.kind === 'all'
        ? 'Filter library…'
        : `Filter ${collectionLabel(libraryCollection, folderNames)}…`,
  )
  const boxLabel = $derived(paperOpen ? 'Search this paper and the other papers' : 'Filter library')

  // Esc empties the box first; pressed again, it is the app's (leave the paper, close the sidebar).
  function onBoxKey(e: KeyboardEvent): void {
    if (e.key === 'Escape' && libraryQuery !== '') {
      libraryQuery = ''
      e.preventDefault()
    } else if (searching && onSearchKey?.(e)) e.preventDefault()
  }

  // Open over a narrow window that is then widened, it takes its place beside the screen again; left
  // open, it would cover the screen the next time the window is narrowed.
  function onResize(): void {
    if (open && !window.matchMedia('(max-width: 720px)').matches) onClose?.()
  }
</script>

<!-- The mode switch + collapse + search moved to the top toolbar (App). The sidebar is now purely
     the contextual list for the active mode. -->
<svelte:window onresize={onResize} />

<aside class="sidebar" class:open>
  {#if mode === 'library' && documents.length > 0}
    <div class="toolbar">
      <div class="search">
        <Icon name="search" size={13} />
        <!-- Library filter narrows the active collection shown in the grid (Decision 5a).
             "Filter", not "Search" — the Ctrl/⌘-K overlay is the one global search. With a paper
             open there is no list to narrow, so the same box searches: that paper, then the others
             (ROADMAP 127). Ctrl/⌘ F comes here. -->
        <input
          type="text"
          bind:value={libraryQuery}
          id="library-box"
          {placeholder}
          aria-label={boxLabel}
          onkeydown={onBoxKey}
        />
        {#if libraryQuery}
          <button
            class="clear"
            onclick={() => (libraryQuery = '')}
            aria-label={paperOpen ? 'Clear search' : 'Clear filter'}
            type="button"
            use:tooltip={paperOpen ? 'Empty the box and show the folders again' : 'Empty the filter'}
          >
            <Icon name="x" size={13} />
          </button>
        {/if}
      </div>
    </div>
  {/if}

  {#if mode === 'chat'}
    <!-- Chat history is App-composed (`screens/chat/ChatHistory.svelte`): the Chat tab's rail,
         with its own filter, select mode and sort. -->
    {@render chatRail?.()}
  {:else if mode === 'library' && searching}
    {@render librarySearch?.()}
  {:else if mode === 'library'}
    <nav class="list" aria-label="Library navigation" bind:this={tree}>
      {#if documents.length === 0}
        <p class="empty">Your folders and file types appear here once you add documents.</p>
      {:else}
        <button
          class="treerow"
          class:active={libraryCollection.kind === 'all'}
          aria-current={libraryCollection.kind === 'all' ? 'true' : undefined}
          onclick={() => onSelectCollection({ kind: 'all' })}
          type="button"
          use:tooltip={'Show every document in the library'}
        >
          <span class="treeicon"><Icon name="library" size={14} /></span>
          <span class="treelabel">All documents</span>
          <span class="count">{documents.length.toLocaleString('en-US')}</span>
        </button>
        <!-- Only while there is something to look at, or while its list is open. -->
        {#if lookCount > 0 || libraryCollection.kind === 'looks'}
          <button
            class="treerow look"
            class:active={libraryCollection.kind === 'looks'}
            aria-current={libraryCollection.kind === 'looks' ? 'true' : undefined}
            onclick={() => onSelectCollection({ kind: 'looks', folder: null })}
            type="button"
            use:tooltip={'Show the papers where something may be wrong or missing, and what to do'}
          >
            <span class="treeicon"><Icon name="triangle-alert" size={14} /></span>
            <span class="treelabel">Needs a look</span>
            <span class="count">{lookCount.toLocaleString('en-US')}</span>
          </button>
        {/if}

        <div class="section-head-row">
          <p class="section-header">Folders</p>
          <button class="managelink" onclick={openManageFolders} type="button" use:tooltip={'Create, rename or delete folders'}>Manage…</button>
        </div>
        {#if folders.length === 0}
          <p class="tree-empty">No folders yet. Create one in Manage…</p>
        {:else}
          {#each folders as f (f.id)}
            {@const members = inFolder.get(f.id) ?? null}
            {@const shown = members && folderRows(members, paperId)}
            <!-- One mark at a time: the open paper's row, when it shows, stands for its folder. -->
            {@const here =
              sameCollection(libraryCollection, { kind: 'folder', value: f.id }) &&
              !shown?.rows.some((d) => d.id === paperId)}
            <div class="folderrow">
              <button
                class="arrow"
                aria-expanded={shown !== null}
                aria-label={`Documents in ${f.name}`}
                onclick={() => pressFolderArrow(f.id, from)}
                type="button"
                use:tooltip={shown ? 'Fold this folder' : 'List this folder’s documents here'}
              >
                <Icon name={shown ? 'chevron-down' : 'chevron-right'} size={14} />
              </button>
              <button
                class="treerow"
                class:active={here}
                aria-current={here ? 'true' : undefined}
                onclick={() => onSelectCollection({ kind: 'folder', value: f.id })}
                type="button"
                use:tooltip={'Show the documents in this folder'}
              >
                <span class="treelabel">{f.name}</span>
                <span class="count">{f.doc_count.toLocaleString('en-US')}</span>
              </button>
            </div>
            {#if members && shown}
              <div class="papers" role="group" aria-label={`Documents in ${f.name}`} data-folder={f.id}>
                {#each shown.rows as d (d.id)}
                  <button
                    class="treerow paper"
                    class:active={d.id === paperId}
                    aria-current={d.id === paperId ? 'page' : undefined}
                    onclick={() => void openPaper(f.id, d.id)}
                    type="button"
                    use:tooltip={`Open “${docLabel(d)}”`}
                  >
                    <span class="treelabel">{d.title ?? d.filename}</span>
                  </button>
                {:else}
                  <p class="tree-empty">No documents in it yet.</p>
                {/each}
                {#if !shown.all}
                  <button
                    class="treerow paper more"
                    onclick={() => onSelectCollection({ kind: 'folder', value: f.id })}
                    type="button"
                    use:tooltip={'Show the documents in this folder'}
                  >
                    Show all {members.length.toLocaleString('en-US')}
                  </button>
                {/if}
              </div>
            {/if}
          {/each}
        {/if}

        {#if types.length >= 2}
          <p class="section-header">Types</p>
          {#each types as g (g.value)}
            <button
              class="treerow"
              class:active={sameCollection(libraryCollection, { kind: 'type', value: g.value })}
              aria-current={sameCollection(libraryCollection, { kind: 'type', value: g.value })
                ? 'true'
                : undefined}
              onclick={() => onSelectCollection({ kind: 'type', value: g.value })}
              type="button"
              use:tooltip={'Show only the documents of this file type'}
            >
              <span class="treeicon"><Icon name="file-text" size={14} /></span>
              <span class="treelabel">{g.value.toUpperCase()}</span>
              <span class="count">{g.count.toLocaleString('en-US')}</span>
            </button>
          {/each}
        {/if}

        {#if dates.length >= 2}
          <p class="section-header">Added</p>
          {#each dates as g (g.value)}
            <button
              class="treerow"
              class:active={sameCollection(libraryCollection, { kind: 'date', value: g.value })}
              aria-current={sameCollection(libraryCollection, { kind: 'date', value: g.value })
                ? 'true'
                : undefined}
              onclick={() => onSelectCollection({ kind: 'date', value: g.value })}
              type="button"
              use:tooltip={'Show the documents added in this period'}
            >
              <span class="treeicon"><Icon name="calendar" size={14} /></span>
              <span class="treelabel">{DATE_BUCKET_LABELS[g.value]}</span>
              <span class="count">{g.count.toLocaleString('en-US')}</span>
            </button>
          {/each}
        {/if}

      {/if}
    </nav>
  {:else if mode === 'graph'}
    <nav class="list graphrail" aria-label="Concept index">
      <!-- The concept index itself is App-composed (ConceptIndex) — the graph data + selection live
           in App, and threading them through this component's props would double its surface. -->
      {@render graphRail?.()}
    </nav>
    <!-- Taxonomy (ADR-028 2b) — a dedicated field-forest modal; an action, not a filter, so no
         active/count. Parked in a pinned footer *outside* the scrolling rail: it is a destination
         rather than an index entry, so it should not drift away as the concept list scrolls. -->
    {#if onOpenTaxonomy}
      <div class="railfoot">
        <button class="treerow" onclick={onOpenTaxonomy} type="button" use:tooltip={'Open Taxonomy: organise concepts and documents into research fields'}>
          <span class="treeicon"><Icon name="tag" size={14} /></span>
          <span class="treelabel">Taxonomy</span>
        </button>
      </div>
    {/if}
  {/if}
</aside>

{#if open}
  <div class="scrim" onclick={onClose} role="presentation"></div>
{/if}

<style>
  .sidebar {
    width: var(--sidebar-width, 260px);
    flex-shrink: 0;
    /* 100% of the .below row (between the toolbar and the status bar) — not 100vh, which would
       overshoot by the toolbar's height now that the sidebar no longer spans the full window. */
    height: 100%;
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    background: var(--bg);
    overflow: hidden;
  }
  /* Search + sort toolbar — fixed header strip above the scrolling list. */
  .toolbar {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.5rem 0.8rem;
    border-bottom: 1px solid var(--border);
  }
  /* A *filter* of the visible list, styled lighter than the header's global search (Ctrl/⌘-K) so
     the two read as different tools: transparent fill, smaller type, border only. */
  .search {
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.5rem;
    border: 1px solid var(--field-border);
    border-radius: 8px;
    background: transparent;
    color: var(--fg-2);
  }
  .search:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 22%, transparent);
  }
  .search input {
    flex: 1;
    min-width: 0;
    font: inherit;
    font-size: var(--text-meta);
    border: none;
    background: none;
    color: var(--fg);
    padding: 0;
  }
  .search input:focus {
    outline: none;
  }
  .search input::placeholder {
    color: var(--fg-2);
  }
  .clear {
    font: inherit;
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg-2);
    padding: 0;
    display: inline-flex;
    flex: none;
  }
  .clear:hover {
    color: var(--fg);
  }
  /* Pinned rail footer — sits below the scrolling `.list`, so its action stays reachable no
     matter how long the concept index gets. `flex: none` keeps it out of the scroll region. */
  .railfoot {
    flex: none;
    padding: 0.4rem;
    border-top: 1px solid var(--border);
  }
  .list {
    flex: 1;
    overflow-y: auto;
    padding: 0.4rem;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
  }
  /* The graph rail hosts its own scrolling regions (concept list / gap list) — the outer nav must
     not double-scroll. */
  .list.graphrail {
    overflow-y: hidden;
  }
  .empty {
    color: var(--fg-2);
    font-size: var(--text-sm);
    padding: 0.6rem;
    line-height: 1.4;
  }
  /* The Folders header carries its own "Manage…" entry point — the only rail section with a
     write path (ADR-025 F1). Baseline-aligned with the label, not a full-width bar. */
  .section-head-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.4rem;
  }
  .managelink {
    font: inherit;
    /* A control, not a label: the walkthrough named it as too small to read and hit. */
    font-size: var(--text-sm);
    cursor: pointer;
    color: var(--fg-2);
    background: none;
    border: none;
    padding: 0.2rem 0.4rem;
    border-radius: 6px;
    flex: none;
  }
  .managelink:hover {
    color: var(--accent);
    background: var(--surface-2);
  }
  /* Library nav tree (L4): single-line rows — icon · label · doc count. */
  .treerow {
    font: inherit;
    font-size: var(--text-md);
    cursor: pointer;
    text-align: left;
    border: 1px solid transparent;
    background: none;
    color: var(--fg);
    border-radius: 8px;
    padding: 0.4rem 0.55rem;
    display: flex;
    align-items: center;
    gap: 0.45rem;
    width: 100%;
    min-width: 0;
  }
  .treerow:hover {
    background: var(--surface);
  }
  .treerow.active {
    background: var(--surface-2);
    border-color: var(--border);
  }
  /* A folder: the arrow where the other rows have their icon, then the row itself. */
  .folderrow {
    display: flex;
    align-items: center;
  }
  .arrow {
    font: inherit;
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg-2);
    border-radius: 6px;
    padding: 0;
    width: 24px;
    height: 24px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
    margin-left: 4px;
  }
  .arrow:hover {
    color: var(--fg);
    background: var(--surface-2);
  }
  .folderrow .treerow {
    flex: 1;
    padding-left: 0.2rem;
  }
  .papers {
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
    margin-left: 1.55rem;
  }
  .treerow.paper {
    font-size: var(--text-sm);
    padding: 0.3rem 0.5rem;
  }
  .treerow.paper.active {
    border-color: var(--accent);
  }
  .treerow.more {
    color: var(--fg-2);
  }
  .treeicon {
    color: var(--fg-2);
    display: inline-flex;
    flex: none;
  }
  .treerow.active .treeicon {
    color: var(--accent);
  }
  .treerow.look,
  .treerow.look .treeicon {
    color: var(--warn-fg);
  }
  .treelabel {
    flex: 1;
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .count {
    font-size: var(--text-xs);
    color: var(--fg-2);
    flex: none;
  }
  .tree-empty {
    color: var(--fg-2);
    font-size: var(--text-meta);
    line-height: 1.4;
    padding: 0 0.55rem;
    margin: 0 0 0.2rem;
  }
  .scrim {
    display: none;
  }

  @media (max-width: 720px) {
    /* Off-canvas drawer, anchored to the .below wrapper (App sets position: relative) so it slides
       in *under* the top toolbar, which stays visible and usable. */
    .sidebar {
      position: absolute;
      top: 0;
      bottom: 0;
      left: 0;
      width: min(85vw, 320px);
      z-index: 20;
      /* Away means gone: only moved off the edge, its rows were still Tab stops nobody could see. */
      visibility: hidden;
      box-shadow: var(--shadow-2);
    }
    .sidebar.open {
      visibility: visible;
      /* An animation of opening it, not a transition of its place: a transition also ran when the
         window was narrowed past 720 px, and drew the sidebar over the screen on its way out. */
      animation: slide-in 0.2s ease;
    }
    .scrim {
      display: block;
      position: absolute;
      inset: 0;
      background: var(--scrim);
      z-index: 15;
    }
  }
  @keyframes slide-in {
    from {
      transform: translateX(-100%);
    }
  }
  @media (prefers-reduced-motion: reduce) {
    .sidebar.open {
      animation: none;
    }
  }
</style>
