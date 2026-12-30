<script lang="ts">
  // The Library workspace (feature-library-browser.md L1, feature-library-redesign.md L4 Phase A):
  // the header bar (and, in select mode, the select bar) over either the library's body or a
  // drilled-in document. The bars are `HeaderBar`; the body here is the summary, the empty
  // Library (the drop target), the filter strip with the grid or list, and the no-match state.
  //
  // Presentational by design. It reads its *preferences* from `library/prefs.svelte.ts`, the
  // select mode from `library/documents.svelte.ts` (ADR-064 choice 5) and its pure helpers from
  // `library.ts`, but everything else arrives as an **explicit prop contract**.
  // That is deliberate: the derived facet pipeline (`facetList`, `keywordsOf`) depends on the
  // keyword-family state, which App owns because a family write also re-points the live facet
  // selection across three domains (PR-2.5 D5). Rather than break that boundary to shorten this
  // list, the dependency surface is written out here where a reviewer can see all of it.
  import Icon from '../../shell/Icon.svelte'
  import DocumentGrid from './DocumentGrid.svelte'
  import DocumentPage from '../document-page/DocumentPage.svelte'
  import FilterStrip from './FilterStrip.svelte'
  import HeaderBar from './HeaderBar.svelte'
  import MetadataToCheck from './MetadataToCheck.svelte'
  import NeedsALook from './NeedsALook.svelte'
  import ReadAgain from './ReadAgain.svelte'
  import Summary from './Summary.svelte'
  import { tick, untrack } from 'svelte'
  import { keepPlace } from '../../lib/shell/keepPlace'
  import { libraryKey } from '../../lib/shell/places'
  import { shell } from '../../lib/shell/shell.svelte'
  import { libPrefs } from '../../lib/library/prefs.svelte'
  import { library, pickDocument } from '../../lib/library/documents.svelte'
  import { folderOf } from '../../lib/library/folderTree'
  import { folderTree } from '../../lib/library/folderTree.svelte'
  import { onWindowBack, refreshMissing } from '../../lib/library/missing.svelte'
  import { toCheckLeft } from '../../lib/library/needsALook'
  import { looks, olderOffered, refreshLooks } from '../../lib/library/needsALook.svelte'
  import { accept, canAccept, openChooser, unavailableReason } from '../../lib/library/accept.svelte'
  import { formatLine, limitPhrase } from '../../lib/library/formats'
  import {
    collectionLabel,
    docsFor,
    type KeywordFacet,
    type LibraryCollection,
  } from '../../lib/library/library'
  import type { LibraryDocument, LibraryFolder } from '../../lib/core/types'
  import { tooltip } from '../../lib/shell/tooltip'

  interface Props {
    /** A chat citation asking for the source pane at a page (ADR-050 D2). Passed straight
     *  through to the browser, which owns the pane. */
    sourceJump?: { docId: string; page: number | null; passage: string; nonce: number } | null
    // --- the document pipeline (App owns the state; these are its derived outputs)
    documents: LibraryDocument[]
    /** Whether the list above is an answer yet — an empty list before the first fetch is
     *  not one, and the empty state below is a claim about the user's library. */
    documentsLoaded: boolean
    visibleDocs: LibraryDocument[]
    facetList: KeywordFacet[]
    keywordsOf: (d: LibraryDocument) => string[]
    openDoc: LibraryDocument | null
    /** id → display name, for the breadcrumb label. */
    folderNames: Map<string, string>
    // --- where the user is
    libraryCollection: LibraryCollection
    libraryDocId: string | null
    libraryQuery: string
    libraryKeywords: string[]
    folders: LibraryFolder[]
    // --- navigation
    onLibraryBack: () => void
    onOpenDocument: (id: string) => void
    /** A keyword of the open document was pressed. */
    onFilterKeyword: (word: string) => void
    onSearchAll: () => void
    onSelectCollection: (c: LibraryCollection) => void
    onSetDocId: (id: string | null) => void
    // --- facets
    onToggleKeywordFacet: (v: string) => void
    onClearKeywordFacets: () => void
    onOpenKeywordFilter: () => void
  }
  const {
    sourceJump = null,
    documents, documentsLoaded, visibleDocs, facetList, keywordsOf, openDoc,
    libraryCollection, libraryDocId, libraryQuery, libraryKeywords, folders,
    folderNames,
    onLibraryBack, onOpenDocument, onFilterKeyword, onSearchAll,
    onSelectCollection, onSetDocId,
    onToggleKeywordFacet, onClearKeywordFacets, onOpenKeywordFilter,
  }: Props = $props()

  // The Summary layout (ROADMAP 112) covers the whole library or one folder: the collections the
  // rail opens as places. A type, a date bucket or a summary's own list is a cut through them, so
  // there the toggle offers Grid and List only and the documents show.
  const summaryScope = $derived<{ folder: string | null } | null>(
    libraryCollection.kind === 'all'
      ? { folder: null }
      : libraryCollection.kind === 'folder'
        ? { folder: libraryCollection.value }
        : null,
  )
  const showSummary = $derived(libPrefs.summaryOpen && summaryScope !== null)
  // These lists filter by name themselves: the facets are the tiles' own.
  const looksDocs = $derived(
    libraryCollection.kind === 'looks' || libraryCollection.kind === 'metadata'
      ? docsFor(documents, libraryCollection, new Date())
      : [],
  )
  // *Metadata to check* is offered over the whole library and over one folder, as the Summary is.
  const toCheck = $derived.by(() => {
    if (summaryScope === null || looks.metadata.length === 0) return 0
    if (summaryScope.folder === null) return toCheckLeft(looks.metadata, looks.fine)
    const ids = new Set(docsFor(documents, libraryCollection, new Date()).map((d) => d.id))
    return toCheckLeft(looks.metadata, looks.fine, (id) => ids.has(id))
  })

  // The list on show, as its scroll position is remembered: one folder in one layout and order.
  const listKey = $derived(
    libraryKey(
      libraryCollection.kind,
      libraryCollection.kind === 'all'
        ? ''
        : libraryCollection.kind === 'issue'
          ? `${libraryCollection.value} ${libraryCollection.folder ?? ''}`
          : libraryCollection.kind === 'looks' || libraryCollection.kind === 'metadata'
          ? (libraryCollection.folder ?? '')
          : libraryCollection.value,
      showSummary ? 'summary' : libPrefs.view,
      libPrefs.sort,
    ),
  )

  function openFromList(id: string): void {
    const list = listKey
    onOpenDocument(id)
    library.openedFrom = { id, list }
    folderTree.from = folderOf(libraryCollection)
  }
  function openFromSummary(id: string): void {
    onOpenDocument(id)
    folderTree.from = folderOf(libraryCollection)
  }
  // A document opened from another's page still goes back to the tile the reading started from.
  function openFromDocument(id: string): void {
    const from = library.openedFrom
    onOpenDocument(id)
    library.openedFrom = from
  }

  // Back from a document: the keyboard is on the tile it was opened from, and the tile is marked
  // for a moment, so the reader sees where they are in the list.
  const MARK_MS = 1600
  let listEl = $state<HTMLElement | null>(null)
  let grid = $state<ReturnType<typeof DocumentGrid> | null>(null)
  let returnedId = $state<string | null>(null)
  let unmark: ReturnType<typeof setTimeout> | undefined
  let reading: string | null = null
  $effect(() => {
    const was = reading
    reading = libraryDocId
    if (was !== null && libraryDocId === null) untrack(() => void comeBack(was))
  })
  $effect(() => () => clearTimeout(unmark))

  async function comeBack(read: string): Promise<void> {
    const from = library.openedFrom
    library.openedFrom = null
    if (from !== null && from.list !== listKey) return // another folder was chosen instead
    const id = from?.id ?? read
    returnedId = id
    clearTimeout(unmark)
    unmark = setTimeout(() => (returnedId = null), MARK_MS)
    await tick()
    // The grid draws only the tiles near the view: a tile out of it is brought in, and the list
    // may still be measuring its rows, so a few tries are given (timers, not animation frames,
    // which stop in a window in the background).
    let tile: HTMLElement | null = null
    for (let attempt = 0; attempt < 20 && tile === null; attempt++) {
      tile = listEl?.querySelector<HTMLElement>(`[data-doc="${CSS.escape(id)}"]`) ?? null
      if (tile === null) {
        grid?.reveal(id)
        await new Promise((done) => setTimeout(done, 16))
      }
    }
    if (!tile) return
    // A tile the reader pressed is where they left it; one reached another way may be out of view.
    if (from === null) tile.scrollIntoView({ block: 'nearest' })
    // The focus moves only when going back took it away, not from the folder list or the top bar.
    const at = document.activeElement
    if (at === null || at === document.body || at.closest('.library')) {
      tile.focus({ preventScroll: true })
    }
  }

  // Which files are gone is asked beside the list (`missing.svelte.ts`): when the Library opens,
  // when the list changes, and when the window comes back to the front, never as tiles are drawn.
  // What needs a look is asked at the same moments but the last: only the library changes it.
  $effect(() => {
    if (!documentsLoaded) return
    if (documents.length > 0) untrack(() => void refreshMissing())
    untrack(() => void refreshLooks())
  })

  function openFilesInSettings(): void {
    // The files that are not in the library are listed, with their state, in Settings > Documents.
    shell.settingsSection = 'documents'
    shell.showSettings = true
  }
</script>

<svelte:window onfocus={onWindowBack} />

  <div class="library">
    <HeaderBar
      {documents}
      {visibleDocs}
      {openDoc}
      {folderNames}
      {libraryCollection}
      {libraryDocId}
      {folders}
      {summaryScope}
      {showSummary}
      {onLibraryBack}
      {onSelectCollection}
      {onSetDocId}
    />

    {#if libraryDocId !== null}
      <DocumentPage
        docId={libraryDocId}
        doc={openDoc}
        onOpenDocument={openFromDocument}
        {onFilterKeyword}
        {sourceJump}
      />
    {:else}
      <section class="libmain edge-scroll" bind:this={listEl} use:keepPlace={listKey}>
        {#if showSummary && summaryScope !== null}
          <Summary
            folderId={summaryScope.folder}
            onOpenCollection={(c) => {
              libPrefs.summaryOpen = false
              onSelectCollection(c)
            }}
            onOpenDocument={openFromSummary}
            onOpenLibrary={() => onSelectCollection({ kind: 'all' })}
            onShowFiles={openFilesInSettings}
          />
        {:else if documents.length === 0 && !documentsLoaded}
          <!-- "Empty" and "not yet known" are different answers, and `documents` starts empty
               either way. Without this the one screen whose job is to say "there is nothing here"
               said it to a user with 98 documents for as long as the fetch took. -->
          <p class="libloading">Loading your library…</p>
        {:else if documents.length === 0}
          <!-- AD4 — the first-run empty state IS the drop target.
               The window has always accepted a drop; on the one screen that exists to say "there
               is nothing here yet", saying nothing about how to change that was the gap. It
               highlights from `accept.dragging`, the same window-level Tauri signal the chooser
               and the full-window veil use — dropping anywhere works, this only says so.
               The old copy said "Point doc_assistant at a folder", which named the code identity
               rather than the product (ADR-012) and described the pre-AD3b model where the library
               was a folder you aimed at rather than somewhere you add documents. -->
          <div class="libempty">
            <div class="emptydrop" class:over={accept.dragging}>
              <span class="state-mark"><Icon name="library" size={26} /></span>
              <strong>{accept.dragging ? 'Drop them now' : 'Your library is empty'}</strong>
              {#if canAccept()}
                <p>Drag files or folders anywhere in this window, or add them from your computer.</p>
                {#if accept.accepts}
                  <p class="formats">
                    {formatLine(accept.accepts.extensions)} · {limitPhrase(accept.accepts)}
                  </p>
                {/if}
                <button class="emptyadd" onclick={openChooser} type="button" use:tooltip={'Choose files or a folder to add to your library'}>
                  <Icon name="plus" size={15} />
                  Add documents…
                </button>
              {:else}
                <!-- Honest degradation rather than a dead button: in a browser the accept surface
                     does not exist at all, and saying so beats a control that cannot work. -->
                <p>{unavailableReason()}</p>
              {/if}
            </div>
          </div>
        {:else if libraryCollection.kind === 'looks'}
          <NeedsALook documents={looksDocs} query={libraryQuery} onOpenDocument={openFromList} />
        {:else if libraryCollection.kind === 'metadata'}
          <MetadataToCheck documents={looksDocs} query={libraryQuery} onOpenDocument={openFromList} />
        {:else}
          {#if libraryCollection.kind === 'all' && olderOffered()}<ReadAgain canPutAway />{/if}
          <FilterStrip
            selected={libraryKeywords}
            resultCount={visibleDocs.length}
            hasKeywords={facetList.length > 0}
            {toCheck}
            onOpenToCheck={() => onSelectCollection({ kind: 'metadata', folder: summaryScope?.folder ?? null })}
            onOpen={onOpenKeywordFilter}
            onRemove={onToggleKeywordFacet}
            onClear={onClearKeywordFacets}
          />
          {#if visibleDocs.length === 0}
            <div class="libempty">
              <span class="state-mark"><Icon name="search" size={26} /></span>
              {#if libraryQuery.trim() !== '' || libraryKeywords.length > 0}
                <strong>No documents match your filters</strong>
                <p>
                  Nothing in {collectionLabel(libraryCollection, folderNames)} matches{#if libraryQuery.trim() !== ''}
                    “{libraryQuery.trim()}”{/if}.
                </p>
                {#if libraryKeywords.length > 0}
                  <button class="widen" onclick={onClearKeywordFacets} type="button" use:tooltip={'Stop filtering by keyword'}>
                    Clear keyword filters
                  </button>
                {/if}
                {#if libraryCollection.kind !== 'all'}
                  <button class="widen" onclick={onSearchAll} type="button" use:tooltip={'Search the whole library instead of this list'}>
                    Search all {documents.length} documents
                  </button>
                {/if}
              {:else}
                <strong>Nothing in {collectionLabel(libraryCollection, folderNames)}</strong>
                <p>This collection is empty right now.</p>
              {/if}
            </div>
          {:else}
            <DocumentGrid
              bind:this={grid}
              scroller={listEl}
              documents={visibleDocs}
              view={libPrefs.view}
              activeKeywords={libraryKeywords}
              {keywordsOf}
              selectMode={library.selectMode}
              selectedIds={library.selected}
              onPick={(id, shift) => pickDocument(visibleDocs.map((d) => d.id), id, shift)}
              onOpenDocument={openFromList}
              {returnedId}
              showAdded={libPrefs.sort === 'added-desc'}
            />
          {/if}
        {/if}
      </section>
    {/if}
  </div>

<style>
  /* Library pane (L4): the bars (HeaderBar) over the grid or the drilled chunk view. */
  .library {
    flex: 1;
    min-height: 0;
    display: flex;
    flex-direction: column;
  }
  .libmain {
    flex: 1;
    overflow-y: auto;
    min-width: 0;
  }
  /* AD4 — the empty state's drop target. Dashed, so it reads as somewhere things go rather than
     as a card; the highlight is driven by the window-level drag signal, not by a DOM dragover
     (Tauri intercepts the OS drag before the DOM sees it). */
  .emptydrop {
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 100%;
    padding: var(--space-6) var(--space-4);
    border: 1.5px dashed var(--border);
    border-radius: 12px;
    transition: border-color 120ms ease, background 120ms ease;
  }
  .emptydrop.over {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, transparent);
  }
  .formats {
    font-size: var(--text-meta);
    margin-top: calc(-1 * var(--space-2));
  }
  .emptyadd {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    padding: var(--space-2) var(--space-3);
    border: 1px solid var(--control-border);
    border-radius: 8px;
    background: var(--surface);
    color: var(--fg);
  }
  .emptyadd:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  @media (prefers-reduced-motion: reduce) {
    .emptydrop {
      transition: none;
    }
  }

  .libloading {
    margin: 2rem auto;
    text-align: center;
    color: var(--fg-2);
    font-size: var(--text-md);
  }
  .libempty {
    max-width: 540px;
    margin: var(--space-6) auto 0;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .libempty strong {
    font-family: var(--font-serif);
    font-size: var(--text-title);
    font-weight: 600;
    color: var(--fg);
  }
  .libempty p {
    color: var(--fg-2);
    font-size: var(--text-sm);
    line-height: 1.6;
    max-width: 46ch;
    margin: var(--space-2) 0 var(--space-4);
  }
  .widen {
    font-size: var(--text-sm);
    color: var(--accent);
    background: var(--surface);
    border: 1px solid var(--control-border);
    border-radius: 999px;
    padding: var(--space-2) var(--space-3);
  }
  .widen:hover {
    border-color: var(--accent);
  }
</style>
