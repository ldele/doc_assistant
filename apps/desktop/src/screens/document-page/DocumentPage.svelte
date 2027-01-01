<script lang="ts">
  // The document page (feature-library-browser.md L1 + the 2026-08-09 user feedback).
  //
  // Blocks in a fixed order — About → What indexing found → Connections → Chunks → Figures →
  // References —
  // each with a heading and an anchor the page's index jumps to. The organisation was already
  // liked; what was missing was that it read as one undifferentiated scroll.
  //
  // This file keeps the block order and its anchors, and the split that puts the source pane
  // beside the page. Its parts, each in its own file: `PageIndex` (the index and
  // *Source*), `FirstPage` and `DocumentHeader` (what the document is: the About block, with
  // `IndexingLine`: what indexing found in one line, and *Re-run…*), the
  // letter-spacing block, `TextCheck` (A2b), `WhatIndexingFound`, `Connections`, `Chunks` (which owns its
  // fetch: collapsed means not fetched),
  // `Figures`, `References`, and `SourceViewer`.
  import { tick } from 'svelte'
  import type { DocReferences, DocumentAbstract, LibraryDocument } from '../../lib/core/types'
  import Chunks from './Chunks.svelte'
  import Connections from './Connections.svelte'
  import DocumentHeader from './DocumentHeader.svelte'
  import FirstPage from './FirstPage.svelte'
  import MarkList from './MarkList.svelte'
  import Figures from './Figures.svelte'
  import PageIndex from './PageIndex.svelte'
  import References from './References.svelte'
  import LetterSpacing from './LetterSpacing.svelte'
  import TextCheck from './TextCheck.svelte'
  import WhatIndexingFound from './WhatIndexingFound.svelte'
  import { refreshDocuments } from '../../lib/library/documents.svelte'
  import { marking, startMarking, stopMarking } from '../../lib/library/marking.svelte'
  import { paperFind } from '../../lib/library/findInPaper.svelte'
  import { pageJump } from '../../lib/library/pageJump.svelte'
  import { changedBlocks } from '../../lib/library/reingest'
  import { shell } from '../../lib/shell/shell.svelte'
  import SourceViewer from './SourceViewer.svelte'
  import { clampSplit, type SourceMode } from '../../lib/library/sourceviewer'
  import type { RecordView } from '../../lib/library/extractionRecord'
  import { libPrefs, setSourceSplit } from '../../lib/library/prefs.svelte'

  let {
    docId,
    doc,
    onOpenDocument,
    onFilterKeyword,
    sourceJump = null,
  }: {
    docId: string | null
    /** The open document's list summary — the metadata block's source. */
    doc: LibraryDocument | null
    onOpenDocument?: (id: string) => void
    onFilterKeyword: (word: string) => void
    /** A request from elsewhere in the app — a chat citation — to open the source pane at a
     *  page, with the cited `passage` (a `chunk_key`) marked on it. `nonce` is what lets the same document+page be asked for twice in a row. */
    sourceJump?: { docId: string; page: number | null; passage: string; nonce: number } | null
  } = $props()

  // The source pane (ROADMAP 18). Closed by default: it is a second read of the same document,
  // and opening it unasked would halve the width of the one the reader came for.
  let viewerOpen = $state(false)
  // Which page the pane should open on, and it is `null` far more often than not — every block
  // opened without asking for its place in the original. `SourceViewer` treats null as "page 1,
  // claiming nothing", which is the honest reading (ADR-050 D2).
  let viewerPage = $state<number | null>(null)
  // The passage the pane was opened for, marked on its page (ROADMAP 24). Only a passage's own
  // buttons set it; every other way in, and closing the pane, leaves none.
  let viewerPassage = $state<string | null>(null)
  $effect(() => {
    if (!viewerOpen) viewerPassage = null
  })

  // --- the top of the page (docs/wireframes/document-page.md) --------------------------------
  //
  // The parts read their own data; what one needs from another passes through here.
  let abstractState = $state<DocumentAbstract['state'] | 'loading' | 'failed'>('loading')
  let source = $state<SourceMode>('loading')
  let pageBeside = $state(false)
  let fileGone = $state<string | null>(null)
  let record = $state<RecordView | null>(null)
  let scrollerWidth = $state(0)
  // A re-run of this document ended while it was open: the list row is read again (which the
  // header, the check and the record follow), and the blocks it changed are mounted again.
  let reread = $state({ figures: 0, references: 0, chunks: 0 })
  function onRerunDone(parts: string[]): void {
    void refreshDocuments()
    const changed = changedBlocks(parts)
    if (changed.figures) reread.figures++
    if (changed.references) reread.references++
    if (changed.chunks) reread.chunks++
  }
  // What the References block read: whether its list was marked, and whether it can be. The warning
  // about the list, further up, offers the same button.
  let references = $state<DocReferences | null>(null)
  const markList = $derived({
    label: references?.place ? 'Mark it again…' : 'Mark the list…',
    tip: references?.cannot_mark ?? 'Show the app the first and the last entry, on the page itself',
    run: () => docId && void startMarking(docId),
    off: references === null || references.cannot_mark !== null,
  })
  // Marking is about the document on screen: *Source* opens for it, and leaving the page ends it.
  $effect(() => {
    const id = docId
    return () => {
      if (id !== null && marking.docId === id) stopMarking()
    }
  })
  let servedMark = -1
  $effect(() => {
    const ask = marking.ask
    if (!ask || marking.docId !== docId || ask.nonce === servedMark) return
    servedMark = ask.nonce
    openForMarking(ask.page)
  })
  function openForMarking(page: number): void {
    viewerPassage = null
    if (!viewerOpen) viewerPage = page
    viewerOpen = true
  }
  // Room for a page beside a readable column of text; under it, *Source* opens the page. With the
  // source pane open the page is already on screen.
  // The scroller's own width: 900 for the two columns, and the page's 1rem on each side.
  const PAGE_BESIDE_MIN = 934
  const room = $derived(scrollerWidth >= PAGE_BESIDE_MIN && !viewerOpen && abstractState !== 'loading')
  const large = $derived(abstractState !== 'found')

  // --- the splitter ------------------------------------------------------------------------
  //
  // Pointer events rather than mouse, so a trackpad, a pen and a touch drag all work from one
  // path; capture, so a fast drag that outruns the 6px handle keeps its grip.
  let splitEl = $state<HTMLDivElement | null>(null)

  function fractionAt(clientX: number): number {
    const box = splitEl?.getBoundingClientRect()
    if (!box || box.width <= 0) return libPrefs.sourceSplit
    return clampSplit((box.right - clientX) / box.width)
  }

  function onSplitDown(e: PointerEvent): void {
    e.preventDefault()
    const handle = e.currentTarget as HTMLElement
    // Capture is an optimisation, not a requirement: it throws for a pointer the browser no
    // longer considers active, and an exception here would abort before the listeners below are
    // attached — leaving a handle that looks grabbed and does nothing. Drag still works without.
    try {
      handle.setPointerCapture(e.pointerId)
    } catch {
      /* ignore — the drag falls back to plain listeners */
    }
    const move = (ev: PointerEvent) => setSourceSplit(fractionAt(ev.clientX))
    const up = (ev: PointerEvent) => {
      try {
        handle.releasePointerCapture(ev.pointerId)
      } catch {
        /* ignore — nothing was captured */
      }
      handle.removeEventListener('pointermove', move)
      handle.removeEventListener('pointerup', up)
      handle.removeEventListener('pointercancel', up)
    }
    handle.addEventListener('pointermove', move)
    handle.addEventListener('pointerup', up)
    handle.addEventListener('pointercancel', up)
  }

  /** Keyboard: a separator that can only be dragged is a separator some people cannot move. */
  function onSplitKey(e: KeyboardEvent): void {
    const step = e.shiftKey ? 0.1 : 0.02
    if (e.key === 'ArrowLeft') {
      e.preventDefault()
      setSourceSplit(libPrefs.sourceSplit + step)
    } else if (e.key === 'ArrowRight') {
      e.preventDefault()
      setSourceSplit(libPrefs.sourceSplit - step)
    } else if (e.key === 'Home') {
      e.preventDefault()
      setSourceSplit(0.46)
    }
  }

  // A jump from outside opens the pane where it was asked to. Keyed on the nonce so a second
  // request for the same page still fires, and guarded on the id so a jump does not open the
  // pane over a *different* document the reader has since navigated to.
  let servedJump = -1
  $effect(() => {
    const jump = sourceJump
    if (!jump || jump.nonce === servedJump || jump.docId !== docId) return
    servedJump = jump.nonce
    viewerOpen = true
    viewerPage = jump.page
    viewerPassage = jump.passage
  })

  // The sidebar's search (ROADMAP 127): a line pressed opens the pane at its page; while the pane is
  // open, the words are marked on whatever page it shows. Leaving an open pane where it is and
  // handing it the line keeps the document from being opened again for each line.
  const find = $derived(
    paperFind.answer?.document_id === docId && paperFind.answer.state === 'found'
      ? { answer: paperFind.answer, words: paperFind.words, place: paperFind.place }
      : null,
  )
  let servedLine = -1
  $effect(() => {
    const place = paperFind.place
    if (!place || place.nonce === servedLine || place.docId !== docId) return
    servedLine = place.nonce
    viewerPassage = null
    if (!viewerOpen) viewerPage = place.line.page
    viewerOpen = true
  })

  // Folded for each document that is opened.
  let foundOpen = $state(false)
  $effect(() => {
    void docId
    foundOpen = false
  })

  // *Needs a look* asks for a page of the document, or for the block that explains a finding.
  let servedAsk = -1
  $effect(() => {
    const ask = pageJump.asked
    if (!ask || ask.nonce === servedAsk || ask.docId !== docId) return
    servedAsk = ask.nonce
    if (ask.block) {
      void toBlock(ask.block)
      return
    }
    viewerPassage = null
    viewerPage = ask.page ?? null
    viewerOpen = true
  })
  // The list was kept, or given back: what follows from it is read again, and the list is what the
  // reader wants to see next.
  function listChanged(): void {
    onRerunDone(['references'])
    void toBlock('doc-references')
  }
  // A block draws once what it says has come, so a few tries are given; then the page stays put.
  // Instant, not smooth: with Chunks expanded the page can be tens of thousands of pixels tall, and
  // smooth-scrolling that distance is a multi-second animation, not a jump.
  async function toBlock(id: string): Promise<void> {
    const asked = docId
    // Unfolded before the scroll: folded at the foot of the page, only its heading would show.
    if (id === 'doc-found') foundOpen = true
    await tick()
    for (let attempt = 0; attempt < 40 && docId === asked; attempt++) {
      const el = document.getElementById(id)
      if (el) return el.scrollIntoView({ block: 'start' })
      await new Promise((done) => setTimeout(done, 50))
    }
  }

  // The index and the block order are the same list — a block cannot be added to one and
  // forgotten in the other. Each id is an anchor below (`doc-about` is on DocumentHeader).
  const BLOCKS = [
    { id: 'doc-about', label: 'About' },
    { id: 'doc-connections', label: 'Connections' },
    { id: 'doc-chunks', label: 'Chunks' },
    { id: 'doc-figures', label: 'Figures' },
    { id: 'doc-references', label: 'References' },
    { id: 'doc-found', label: 'What indexing found' },
  ]
</script>

<section class="browser">
  {#if !docId}
    <p class="hint">Select a document from the sidebar to read it.</p>
  {:else}
    <PageIndex blocks={BLOCKS} onJump={(id) => void toBlock(id)} bind:viewerOpen bind:viewerPage />

    <div class="split" bind:this={splitEl}>
    <div class="scroller edge-scroll" class:split-open={viewerOpen} bind:clientWidth={scrollerWidth}>
    <FirstPage
      {docId}
      {room}
      {large}
      onOpen={() => {
        viewerOpen = true
        viewerPage = null
        viewerPassage = null
      }}
      bind:mode={source}
      bind:shown={pageBeside}
      bind:gone={fileGone}
    />
    <DocumentHeader {docId} {doc} {source} {pageBeside} {fileGone} {record} {onRerunDone} {onFilterKeyword} bind:abstractState />
    <!-- A2b: paragraphs of this document written to an AI rather than a reader. Renders nothing
         for a document with nothing found, which is nearly every document. -->
    <div class="beside" class:under={!large}>
    <TextCheck
      {docId}
      listed={doc}
      onShowPage={(page) => {
        viewerOpen = true
        viewerPage = page
        viewerPassage = null
      }}
    />
    </div>

    <!-- E4 (ADR-027 D1): what this document is *near* + who cites it. What it cites is the
         References block at the foot. Advisory; degrades to one quiet line on failure. -->
    <div class="block beside" id="doc-connections">
      <Connections {docId} {onOpenDocument} />
    </div>

    <div class="block under" id="doc-chunks">
      {#key reread.chunks}<Chunks {docId} {doc} bind:viewerOpen bind:viewerPage bind:viewerPassage />{/key}
    </div>

    <!-- L1b: figures, addressed separately from the text chunks — a figure is a different
         kind of object, and the panel states which of them are searchable. -->
    <div class="block" id="doc-figures">
      {#key reread.figures}<Figures {docId} />{/key}
    </div>

    <div class="block" id="doc-references">
      {#if marking.docId === docId}
        <MarkList
          {docId}
          pageOpen={viewerOpen}
          onShowPage={() => openForMarking(marking.ask?.page ?? 1)}
          onKept={() => listChanged()}
        />
      {/if}
      <References
        {docId}
        {markList}
        version={reread.references}
        onOwnList={() => listChanged()}
        {onOpenDocument}
        bind:data={references}
      />
    </div>

    <!-- ADR-056, T-009: what extraction did to this document's letter-spaced runs, at the foot of
         the page and folded once ruled. Renders nothing for a document that has none. -->
    <LetterSpacing
      {docId}
      listed={doc}
      onShowPage={(page) => {
        viewerOpen = true
        viewerPage = page
        viewerPassage = null
      }}
      onOpenSettings={() => {
        shell.settingsSection = 'documents'
        shell.settingsAnchor = 'spacing'
        shell.showSettings = true
      }}
    />

    <!-- 0.9.0: the document's extraction record (docs/wireframes/extraction-record.md S2/S3). -->
    <div class="block" id="doc-found">
      <WhatIndexingFound {docId} listed={doc} {markList} bind:record bind:open={foundOpen} />
    </div>
    </div>

    {#if viewerOpen}
      <!-- A focusable `separator` IS the ARIA window-splitter pattern: the role is
           non-interactive until it takes a `tabindex`, which is exactly what makes the split
           movable without a pointer. The two rules below fire on the shape, not the mistake. -->
      <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div
        class="splitter"
        role="separator"
        aria-label="Resize the source pane"
        aria-orientation="vertical"
        aria-valuenow={Math.round(libPrefs.sourceSplit * 100)}
        aria-valuemin={25}
        aria-valuemax={75}
        tabindex="0"
        onpointerdown={onSplitDown}
        onkeydown={onSplitKey}
        ondblclick={() => setSourceSplit(0.46)}
      ></div>
      <SourceViewer
        {docId}
        citedPage={viewerPage}
        passageKey={viewerPassage}
        {find}
        onClose={() => {
          viewerOpen = false
          viewerPage = null
        }}
      />
    {/if}
    </div>
  {/if}
</section>

<style>
  /* The pane is a column: a fixed index strip, then everything that scrolls. `min-height: 0`
     is load-bearing — without it a flex child refuses to shrink and the inner scroller never
     gets a scrollbar. */
  .browser {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
  }
  /* The split (ROADMAP 18). A row, so the pane sits *beside* the document rather than over it —
     the reader is comparing the two, which an overlay makes impossible. */
  .split {
    flex: 1;
    display: flex;
    gap: 0.7rem;
    min-height: 0;
    min-width: 0;
  }
  .scroller {
    flex: 1;
    overflow-y: auto;
    min-height: 0;
    padding-block: 0.8rem;
  }
  /* The source pane is on the right then, so only the left side is free. */
  .scroller.split-open {
    margin-right: 0;
    padding-right: 0;
  }
  /* A 3px rule with a 9px grab area: thin enough to read as a divider, wide enough to catch a
     pointer. The cursor is the affordance — nothing else advertises it, and nothing needs to. */
  .splitter {
    flex: none;
    width: 9px;
    margin: 0 -3px;
    cursor: col-resize;
    background: transparent;
    border: none;
    position: relative;
    touch-action: none;
  }
  .splitter::after {
    content: '';
    position: absolute;
    inset: 0 3px;
    border-radius: 2px;
    background: transparent;
  }
  .splitter:hover::after,
  .splitter:focus-visible::after {
    background: var(--accent);
  }
  .splitter:focus-visible {
    outline: none;
  }
  @media (max-width: 900px) {
    /* Stacked: there is no horizontal split to drag. */
    .splitter {
      display: none;
    }
  }
  /* Below this the split would give each half too little to be readable, so the pane stacks
     under the document instead of beside it. */
  @media (max-width: 900px) {
    .split {
      flex-direction: column;
      overflow-y: auto;
    }
    /* Source takes its height first: without one of its own the document shrank to a sliver, and
       what it says to press on the page with it. */
    .scroller.split-open {
      flex: none;
      height: 45vh;
    }
  }
  /* Beside the first page while it lasts, as a column of its own; `under` starts below it. */
  .beside {
    display: flow-root;
  }
  .under {
    clear: right;
  }
  .hint {
    color: var(--fg-2);
    margin-top: 2rem;
    text-align: center;
  }
  .block {
    /* No sticky strip to clear any more — just enough that a jumped-to heading is not flush
       against the top edge. */
    scroll-margin-top: 0.5rem;
  }
</style>
