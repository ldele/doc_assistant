<script lang="ts">
  import { tick, untrack } from 'svelte'
  import type {
    ChatSetup,
    ConversationDetail,
    KeywordFamilyProposal,
    MemberBreadth,
    SourceView,
    TurnResult,
  } from './lib/core/types'
  import {
    compareRetrieval,
    getConceptPresence,
    getConversation,
    getHealth,
    getRepair,
    isOpening,
    getSetup,
    exportConversation,
    listKeywordFamilies,
    deleteDocument,
    locateChunk,
    streamChat,
    stopChat,
    bulkUpdateConversations,
    updateConversationMeta,
    continueInNewChat,
    resumeChat,
  } from './lib/core/api'
  import { GRAPH_TAB_ENABLED } from './lib/core/features'
  import { recheckDue } from './lib/settings/setup'
  import { passagesFor } from './lib/chat/claims'
  import { canStop, leftNothing, newTurn, stopTurn, takeEvent, type TurnState } from './lib/chat/turn'
  import Chat from './screens/chat/Chat.svelte'
  import Settings from './screens/settings/Settings.svelte'
  import SourcePanel from './screens/chat/SourcePanel.svelte'
  import Sidebar from './shell/Sidebar.svelte'
  import Library from './screens/library/Library.svelte'
  import SearchResults from './screens/library/SearchResults.svelte'
  import Icon from './shell/Icon.svelte'
  import AddDocumentsReview from './screens/library/AddDocumentsReview.svelte'
  import AddDocumentsChooser from './screens/library/AddDocumentsChooser.svelte'
  import AddKeyword from './screens/library/AddKeyword.svelte'
  import FilterByKeyword from './screens/library/FilterByKeyword.svelte'
  import ManageKeywords from './screens/manage-keywords/ManageKeywords.svelte'
  import MakeFolder from './screens/library/MakeFolder.svelte'
  import ManageFolders from './screens/library/ManageFolders.svelte'
  import EditMetadata from './screens/library/EditMetadata.svelte'
  import DeleteDocument from './screens/library/DeleteDocument.svelte'
  import RerunIngestion from './screens/document-page/RerunIngestion.svelte'
  import RerunReport from './screens/document-page/RerunReport.svelte'
  import ConfirmDialog from './shell/ConfirmDialog.svelte'
  import Graph from './screens/graph/Graph.svelte'
  import ConceptIndex from './screens/graph/ConceptIndex.svelte'
  import ChatHistory from './screens/chat/ChatHistory.svelte'
  import NewChatDefaults from './screens/chat/NewChatDefaults.svelte'
  import ContinueInANewChat from './screens/chat/ContinueInANewChat.svelte'
  import KeyboardShortcuts from './shell/KeyboardShortcuts.svelte'
  import About from './shell/About.svelte'
  import Taxonomy from './screens/taxonomy/Taxonomy.svelte'
  import GlobalSearch from './shell/GlobalSearch.svelte'
  import Topbar from './shell/Topbar.svelte'
  import StatusBar from './shell/StatusBar.svelte'
  import {
    type LibraryCollection,
    folderNameMap,
    docsFor,
    facetFilter,
    familyCanonicalMap,
    familyUnitsOf,
    remapSelection,
    unitDocCounts,
    filterDocs,
    keywordFacets,
    sortDocs,
    sameCollection,
  } from './lib/library/library'
  import { ownUnits } from './lib/library/keywordEdits'
  import { type FoundAt, searchEverything } from './lib/shell/search'
  import { rememberSearch, useAskedSearches } from './lib/shell/searchWindow.svelte'
  import { forgetWords, showTurn } from './lib/chat/showTurn'
  // Per-domain reactive state (`.svelte.ts` = a rune module). Cross-domain orchestration —
  // selectMode, the nav-history observer, the readiness gate, the chat-scope guard — stays in
  // this file on purpose: splitting it would only hide the coupling across import graphs.
  import {
    graph,
    graphLoaded,
    invalidateGraph,
    loadConceptGraph,
    rebuildGraph,
    restoreGraph,
    useGraphHygiene,
    useGraphOpening,
  } from './lib/graph/graph.svelte'
  import { fillsGraphStop } from './lib/graph/opening'
  import {
    checkTaxonomyFields,
    closeTaxonomy,
    moreProposals,
    openTaxonomy,
    reviewProposal,
    selectTaxonomyField,
    taxonomy,
    taxonomyAddEdge,
    taxonomyAttachDocument,
    taxonomyDoors,
    taxonomyRemoveEdge,
  } from './lib/library/taxonomy.svelte'
  import { closeRerun, closeRerunReport, rerun, rerunReport } from './lib/library/reingest.svelte'
  import {
    closeDeleteDocument,
    closeEditMetadata,
    library,
    refreshDocuments,
    resetMetadata,
    restoreDocuments,
    saveMetadata,
  } from './lib/library/documents.svelte'
  import { useFindInPaper } from './lib/library/findInPaper.svelte'
  import { similarOpenedElsewhere, similarPressed } from './lib/library/similar.svelte'
  import {
    addDocsToFolder,
    closeManageFolders,
    createLibraryFolder,
    deleteLibraryFolder,
    folders,
    refreshFolders,
    removeDocFromFolder,
    renameLibraryFolder,
    restoreFolders,
  } from './lib/library/folders.svelte'
  import {
    addFamilyMemberKeyword,
    closeManageKeywords,
    createFamily,
    deleteFamily,
    dismissProposal,
    keywords,
    previewFamilyDeletion,
    removeFamilyMemberKeyword,
    renameFamily,
    runDetectFamilies,
    setFamilyOnGraph,
    setFormBreadth,
  } from './lib/library/keywords.svelte'
  import { libPrefs } from './lib/library/prefs.svelte'
  import { sidebarPrefs, startSidebarResize, toggleSidebarCollapsed } from './lib/shell/prefs.svelte'
  // Shell chrome state (leaf module — imports no sibling state). Phase 2 lets the pane components
  // import this directly instead of taking ~20 props each.
  import { afterRepair } from './lib/settings/repair'
  import { isOwnEngine } from './lib/shell/engine'
  import { currentTrouble, engineAnswers, shell } from './lib/shell/shell.svelte'
  import {
    accept,
    clearPending,
    loadAccepts,
    watchDrops,
  } from './lib/library/accept.svelte'
  import { formatLine, limitLine } from './lib/library/formats'
  import { previewNames, remainderLabel, summarise } from './lib/library/accept'
  import { ingestRun, watchIngest } from './lib/core/ingest.svelte'
  import Indexing from './shell/Indexing.svelte'
  import EngineTrouble from './shell/EngineTrouble.svelte'
  import LibrarySwitchFailed from './shell/LibrarySwitchFailed.svelte'
  import { canZoom, clearLibrarySwitch, pendingLibrarySwitch, engineState, libraryOpened, onEngineState, takeRepairMark } from './lib/core/tauri'
  import { CHAT_COLUMN, WIDE_COLUMN, sideGap } from './lib/shell/column'
  import { HEARTBEAT_MS, OPENING_POLL_MS, backoffDelayMs, silentPhase, snapshotLine, startupPhase } from './lib/shell/startup'
  import {
    chat,
    freshSessionId,
    nextTurnId,
    autogrow,
    resetComposer,
    resetTurnIds,
    setPinned,
    useChatScroll,
    useSearchReady,
  } from './lib/chat/chat.svelte'
  import {
    archiveConversation,
    archiveConversations,
    conversations,
    pinConversation,
    refreshConversations,
    renameConversation,
    restoreConversations,
  } from './lib/chat/conversations.svelte'
  import { createOpener, type Opening } from './lib/chat/opener'
  import { readStep } from './lib/chat/steps'
  import { sendsNow } from './lib/chat/waiting'
  import { goesNow, queued } from './lib/chat/queue'
  import { chatKey, forgetPlace } from './lib/shell/places'
  import { tooltip } from './lib/shell/tooltip'
  import { keyAction, repeatsWhenHeld, takesText } from './lib/shell/keys'
  import { allGiveWay, openCount } from './lib/shell/dialogs'
  import { changeZoom } from './lib/shell/zoom.svelte'
  import {
    closeContinue,
    loadDefaults,
    loadModes,
    modeName,
    openContinue,
    refreshLiveSetup,
    resetStart,
    saveDefaults,
    setup,
  } from './lib/chat/setup.svelte'
  import type { FolderChoice } from './lib/chat/setup'

  // Conversation history (feature-conversation-history.md). `viewing` is the session_id shown as a
  // read-only transcript; `null` means the live chat (composer + claims bound to `chat.sessionId`).
  // ADR-061 choice 7: the library a switch just asked for ('' = the app's own), read once across the
  // reload the switch needs; cleared when the new backend answers.
  let switchAsked = $state<string | null>(pendingLibrarySwitch())

  // ADR-062: what the shell knows of its engine. An exit is told when it happens, so the window
  // asks at once instead of at the next heartbeat.
  const engineKnown = engineState().then((s) => {
    shell.engine = s
  })
  $effect(() =>
    onEngineState((s) => {
      shell.engine = s
      if (s.state !== 'running') void checkEngine()
    }),
  )
  const trouble = $derived(currentTrouble())

  /** The engine's health, from this window's own engine only: another one on the port, left by an
   *  earlier launch or a developer's, would answer this read and refuse every change. */
  async function askHealth(): ReturnType<typeof getHealth> {
    await engineKnown
    const h = await getHealth()
    if (!isOwnEngine(h, shell.engine)) throw new Error('another engine answers on the port')
    return h
  }

  /** After a repair: its outcome, on the page that has the next step. */
  async function showRepair(): Promise<void> {
    if (!takeRepairMark()) return
    let page: 'documents' | 'storage' = 'storage'
    try {
      page = afterRepair((await getRepair()).outcome)
    } catch {
      // The Storage page reads it again, and says so if it cannot.
    }
    shell.settingsSection = page
    shell.reindexAsked = page === 'documents' && shell.status === 'ready'
    shell.showSettings = true
  }
  let viewing = $state<string | null>(null)
  let viewedConvo = $state<ConversationDetail | null>(null)
  // A past chat pressed and not on screen yet: its row is marked at once, and the chat pane says
  // when it is slow or could not be read (lib/chat/opener.ts).
  let opening = $state<Opening | null>(null)
  const opener = createOpener(getConversation, (o) => (opening = o))
  const openingChat = $derived(
    opening && (opening.slow || opening.failed)
      ? {
          title: conversations.list.find((c) => c.session_id === opening?.id)?.title ?? '',
          failed: opening.failed,
        }
      : null,
  )
  // Resume (fresh-context): a reopened past chat the user chose to *continue*. Its chat.turns render
  // read-only above the composer for reference; `chat.sessionId` is switched to it so new chat.turns thread
  // to the same conversation and persist. The in-memory backend session starts fresh (empty
  // history), so new questions are standalone corpus queries — no replay of the old chat.turns.
  let resumedHistory = $state<ConversationDetail | null>(null)

  // Global-search overlay (docs/specs/feature-app-shell-search-collapse.md, sub-item a). A
  // navigation search over chats + documents, opened from the header or Cmd/Ctrl-K. App owns the
  // query + derives the results by title (searchEverything is pure/tested); what the chats say is
  // asked of the engine (searchWindow.svelte.ts); GlobalSearch renders both.
  useAskedSearches(() => shell.status === 'ready')

  // Library space (feature-library-browser.md L1; nav redesign feature-library-redesign.md L4
  // Phase A). `mode` swaps the sidebar + main pane between Chat and Library; the chat state
  // (chat.turns/viewing/chat.sessionId) is untouched by the switch. Navigation model: the rail picks the
  // active *collection*, the main pane shows it as an inventory grid, and opening a document
  // drills down in place to the chunk view (breadcrumb + Back walk back up).
  // The document list, its dialogs and the select mode are `lib/library/documents.svelte.ts`.
  let libraryCollection = $state<LibraryCollection>({ kind: 'all' })
  let libraryDocId = $state<string | null>(null)
  let libraryQuery = $state('')
  // Selected keyword facets (AND). Orthogonal to the collection — session-scoped, non-persistent
  // (a filter, not a preference), resets on reload like the search query. `keywordFilterOpen` toggles
  // the two-pane picker overlay; the inline strip shows only the selected keywords + the trigger.
  let libraryKeywords = $state<string[]>([])
  let keywordFilterOpen = $state(false)
  // With a paper open the sidebar's box searches it and the other papers (ROADMAP 127).
  let searchResultsEl = $state<ReturnType<typeof SearchResults> | null>(null)
  useFindInPaper(() => libraryDocId, () => libraryQuery, () => shell.status === 'ready')
  // Families need their own latch, not `library.loaded`. The graph path loads documents (the ego
  // panel resolves doc_ids → titles) without the family list, so once it has run, the library's
  // `!library.loaded` guard skips the family fetch forever — and Manage keywords opens listing
  // zero families on a library with 357. Found 2026-08-30 by making that view the graph empty
  // state's primary action; the graph's per-concept "Edit" has had the same hole since it shipped.
  let familiesLoaded = false
  // The overlay's results, derived from the live chat + document lists (both already client-side).
  const searchResults = $derived(searchEverything(shell.searchQuery, conversations.list, library.list))

  // The last session's library, folders, chat list and graph, shown at launch until the engine
  // answers (lib/core/lastSession.ts): the packaged backend takes tens of seconds to start, and
  // the window used to sit empty meanwhile. `library.loaded` stays false, so every list is
  // still fetched for real; the readiness gate refreshes them all once the engine is up.
  const restoredDocuments = restoreDocuments()
  const restoredFolders = restoreFolders()
  const restoredChats = restoreConversations()
  const restoredGraph = restoreGraph()
  let lastSession = $state(
    restoredDocuments || restoredFolders || restoredChats || restoredGraph,
  )
  // A8a (ADR-025's addendum to S9): the chat's folders are chosen on the start screen and stored
  // on the chat by its first turn; the chat line always names them, which is the safeguard S9's
  // unstored scope used to be. Before the first turn the start screen's choice travels; after it
  // the backend reads the stored setup and ignores what is sent. Deliberately separate from
  // `libraryCollection`: filtering the Library grid and scoping a chat are two intentions.
  function scopeFolderIds(): string[] | null {
    return setup.live ? setup.live.folder_ids : setup.startFolders
  }
  // The documents in the library, for *All documents · N* (the Library's list, read when ready).
  const libraryCount = $derived(library.list.length)
  // What the defaults could not keep, said on the start screen (W2, ADR-025 F2).
  const startNotice = $derived.by(() => {
    const d = setup.defaults
    if (!d) return ''
    const parts: string[] = []
    if (d.missing_folders.length > 0) {
      const names = d.missing_folders.join(', ')
      parts.push(
        d.nothing_left
          ? `Your default folders (${names}) no longer exist, so this chat would search nothing: tick where to search.`
          : `Left out of your defaults, since they no longer exist: ${names}.`,
      )
    }
    if (d.mode_missing) parts.push(`Your default mode ${d.mode_missing} no longer exists; ${d.mode_name} is used.`)
    return parts.join(' ')
  })
  let savedNote = $state('')
  async function makeStartDefault(): Promise<void> {
    const ok = await saveDefaults(setup.startModeId, setup.startFolders)
    const where =
      setup.startFolders === null
        ? 'the whole library'
        : setup.startFolders
            .map((id) => folders.list.find((f) => f.id === id)?.name ?? 'a folder that no longer exists')
            .join(', ')
    savedNote = ok
      ? `Saved: every New chat starts as ${modeName(setup.startModeId)}, searching ${where}.`
      : 'The defaults could not be saved. Try again.'
  }
  async function saveDefaultsFromWindow(modeId: string, choice: FolderChoice): Promise<boolean> {
    const ok = await saveDefaults(modeId, choice)
    // An empty New chat on screen opens from the new defaults; a chat with turns keeps its own.
    if (ok && chat.turns.length === 0 && !setup.live && !resumedHistory) resetStart()
    return ok
  }

  // Concept graph — state + its loader/rebuild live in `lib/graph/graph.svelte.ts`; lazy-loaded on
  // first entry to Graph mode (see selectMode). Only the cross-domain bits stay here.
  function selectGraphConcept(id: string): void {
    graph.selectedId = id
    graph.chosenId = null // the person picked it: the panel stops saying the app did
    graph.offGraph = null
    shell.sidebarOpen = false // mobile drawer: selecting navigates, like selectCollection
  }
  // A concept the graph does not map, reached by the index's vocabulary search (ADR-053): the
  // panel shows its definition without a neighbourhood.
  function selectOffGraphConcept(id: string, label: string): void {
    graph.selectedId = null
    graph.offGraph = { id, label }
    shell.sidebarOpen = false
  }
  useGraphHygiene() // intra-domain: a rebuild can drop the selected concept
  useGraphOpening(() => shell.mode === 'graph')
  // Where the chat transcript stands. Getters, because both are conversation-view state owned here
  // and the effects must re-run when they change.
  useChatScroll(() => viewing, () => resumedHistory !== null)
  useSearchReady(() => shell.status === 'ready')

  // Taxonomy view (docs/specs/feature-taxonomy-view.md, ADR-028 2b). A dedicated modal that renders
  // the curated field forest + *places* concepts/documents onto it. App owns the data; Taxonomy
  // is a dumb renderer. Opened from the Library rail, or from a graph node's Place action (which
  // preselects that concept via `taxonomy.focusConceptId`). Decoupled from the top-level nav — it's a
  // global overlay like Settings/Search, so it opens from any mode.

  // Deep-link from a graph node to curate its concept (ADR-017 A1 — the graph never writes the
  // vocabulary; the Manage-keywords view owns every edit). Switches to Library and opens the view
  // on that row: with terms listed too (ADR-054) the view is a few hundred rows long, and "take
  // this term on" that lands at the top of them leaves the user to find the term again.
  function manageConcept(conceptId: string, _label: string): void {
    keywords.focusId = conceptId
    curateVocabulary()
  }

  // The graph's empty state sends people here (ADR-018's curation lives in the keywords view, and
  // ADR-017 A1 keeps the graph read-only over the vocabulary). Same destination as the per-concept
  // "Edit" above, which is why that one now delegates — one door, one implementation.
  // Reached from the Graph tab only, so the view opens on its Concepts section (a row to focus on
  // wins over that: `manageConcept` above sets one first).
  //
  // The view is an overlay, and it opens over the Graph: it used to switch to the Library first,
  // only because entering the Library is what loads the two lists it shows — so closing it left
  // the user on a tab they had not asked for. The lists are loaded here instead.
  function curateVocabulary(): void {
    if (!library.loaded) void refreshDocuments()
    if (!familiesLoaded) void refreshFamilies()
    keywords.onConcepts = true
    keywords.manageOpen = true
  }

  // Cross-domain wrapper over the taxonomy module: the attach picker lists *documents*, which
  // lazy-load only on entering the Library, so a user who opens the modal from Chat or Graph would
  // otherwise get an empty picker. The document list is library state, so the pull stays here
  // rather than reaching across from `taxonomy.svelte.ts`.
  function openTaxonomyView(focusConceptId: string | null = null): void {
    if (!library.loaded) void refreshDocuments()
    void openTaxonomy(focusConceptId)
  }

  // Pipeline: active collection → search filter (Decision 5a) → keyword facets (AND) → sort.
  // Facets are orthogonal to the collection: switching collection keeps them, and the facet chips
  // grey out relative to the current searched pool. `facetList` drives the facet bar; the selected
  // keywords also drive the tile highlight + first-position ordering.
  // Family collapse (PR-1) sits ahead of the facet math: `keywordsOf` maps each doc's raw
  // keywords through the family canonical map (identity when no families exist — byte-identical
  // to pre-PR-1 behavior), then `keywordFacets`/`facetFilter` operate on those collapsed units.
  const familyCanonicalOf = $derived(familyCanonicalMap(keywords.families))
  const keywordsOf = $derived(familyUnitsOf(familyCanonicalOf))
  const folderNames = $derived(folderNameMap(folders.list))
  const collectionDocs = $derived(docsFor(library.list, libraryCollection, new Date()))
  const searchedDocs = $derived(filterDocs(collectionDocs, libraryQuery))
  const facetList = $derived(keywordFacets(searchedDocs, libraryKeywords, keywordsOf))
  // Documents per unit over the pre-facet pool — the rare-tail split (PR-2.7 F4) must not
  // shift as the user toggles keywords, and `KeywordFacet.count` is relative to the faceted
  // pool, so it cannot be reused for this.
  const facetDocCounts = $derived(unitDocCounts(searchedDocs, keywordsOf))
  const ownFacets = $derived(ownUnits(searchedDocs, familyCanonicalOf))
  // The Manage view's pool lists *raw* keyword names (a family's members), so its rare split
  // counts raw keywords over the whole library rather than family units over a collection.
  const rawKeywordDocCounts = $derived(unitDocCounts(library.list))
  const visibleDocs = $derived(
    sortDocs(facetFilter(searchedDocs, libraryKeywords, keywordsOf), libPrefs.sort),
  )
  // The corpus's full raw-keyword universe (unfiltered by collection/search), for the Manage view.
  const allKeywords = $derived.by(() => {
    const s = new Set<string>()
    for (const d of library.list) for (const k of d.keywords) s.add(k)
    return [...s]
  })
  // Breadcrumb label for the open document, from the cached list (the chunk view fetches its
  // own detail; a stale/missing entry just hides the crumb).
  const openDoc = $derived(
    libraryDocId ? (library.list.find((d) => d.id === libraryDocId) ?? null) : null,
  )

  // Which citation panel is open — keyed by a turn *key* (a live turn's id as string, or a past
  // turn's record_id) so a click resolves against the right turn in either mode.
  function resolveSource(turnKey: string, n: number): SourceView | null {
    // Read-only transcripts (a viewed chat, or a resumed chat's history) key by record_id;
    // a resumed chat also has live chat.turns below, so fall through to those if not found here.
    const detail = viewedConvo ?? resumedHistory
    // A8a: a new chat's carried exchanges are read-only turns too, keyed by their record id.
    const readonlyTurns = [...(detail?.turns ?? []), ...(viewedConvo ? [] : setup.carried)]
    if (readonlyTurns.length > 0) {
      const t = readonlyTurns.find((t) => t.record_id === turnKey)
      const s = t?.sources.find((s) => s.n === n)
      // A rehydrated source is degraded — no markers/figures/evaluation (not persisted). Shape it
      // as a SourceView so SourcePanel/SourceCard render it unchanged.
      if (s) {
        return { n: s.n, citation: s.citation, excerpt: s.excerpt, figure_id: null, chunk_key: null, markers: [], reranker_score: 0, evaluation: null, addressed_to_ai: [] }
      }
    }
    const t = chat.turns.find((t) => String(t.id) === turnKey)
    return t?.result?.sources.find((s) => s.n === n) ?? null
  }
  // A clicked claim opens every passage it cites (0.8.0 walk, item 25); a citation, its one.
  const activeSources = $derived.by((): SourceView[] => {
    const a = chat.activeCitation
    if (!a) return []
    const ns = a.ns && a.ns.length > 0 ? a.ns : [a.n]
    const found = ns.flatMap((n) => resolveSource(a.turnKey, n) ?? [])
    return passagesFor(found, ns)
  })

  // On a wide window a source opens as a column beside the answer, so the cited sentence stays in
  // view and another citation can be clicked (ADR-063, amended 2026-12-20); below this width there
  // is no room for both, and it stays the side panel over the answer.
  const SOURCE_COLUMN_MIN_WINDOW = 1100
  let wideWindow = $state(false)
  $effect(() => {
    const query = window.matchMedia(`(min-width: ${SOURCE_COLUMN_MIN_WINDOW}px)`)
    wideWindow = query.matches
    const onChange = (e: MediaQueryListEvent) => (wideWindow = e.matches)
    query.addEventListener('change', onChange)
    return () => query.removeEventListener('change', onChange)
  })
  const sourceOpen = $derived(chat.activeCitation !== null && activeSources.length > 0)
  const sourceDocked = $derived(sourceOpen && wideWindow && shell.mode === 'chat')

  // The page's column is centred, and the wheel has to work over its sides too. So <main> takes the
  // whole width and gives its sides as `--page-side`: bars and text keep the column, and what
  // scrolls reaches across them (`.edge-scroll`, shared.css).
  let mainWidth = $state(0)
  const pageSide = $derived(sideGap(mainWidth, shell.mode === 'chat' ? CHAT_COLUMN : WIDE_COLUMN))


  // Re-pull /api/health after an ingest so the header chunk count + the empty-corpus banner
  // reflect the new corpus (the backend rebuilds the controller before reporting "done").
  async function refreshHealth(): Promise<void> {
    try {
      const h = await askHealth()
      if (!isOpening(h)) {
        shell.health = h
        shell.status = 'ready'
      }
    } catch {
      // leave the prior health/status; a transient blip shouldn't blank the header
    }
    // ADR-034: indexing a folder can complete the setup checklist, so the banner must re-read it.
    void refreshSetup()
  }

  // When the window comes back to the front, ask the engines again: Ollama closed while the app
  // ran must not keep reading as present (0.8.0 walk, item 12). Held to one probe per
  // FOCUS_RECHECK_MS; the probe asks only servers on this computer.
  let lastSetupProbe: number | null = null
  function onWindowFocus(): void {
    void checkEngine()
    if (engineAnswers() && recheckDue(lastSetupProbe, Date.now())) void refreshSetup()
  }

  // First-run readiness (ADR-034). Failure is silent on purpose: this drives an advisory banner,
  // and a blip must not put a "finish setup" card in front of a working install.
  async function refreshSetup(): Promise<void> {
    lastSetupProbe = Date.now()
    try {
      shell.setup = await getSetup()
    } catch {
      // keep whatever we last knew
    }
  }

  // App menu (☰) + its two info modals (keyboard shortcuts, about). The menu is the top-toolbar's
  // "more" surface; Settings has its own gear too (a fast path), so it appears in both.

  // Browser-style navigation history (top-toolbar ← →). A "view" is the navigable snapshot: the
  // mode plus each mode's location (library collection + open document, graph selection). A passive
  // $effect observes those four fields and records a new entry whenever they change; ← / → replay a
  // recorded entry through the real navigation paths. Chat is tracked at mode granularity (opening a
  // past conversation is its own in-rail affordance, not a history step).
  type NavEntry = {
    mode: 'chat' | 'library' | 'graph'
    collection: LibraryCollection
    docId: string | null
    graphId: string | null
    /** The term off the graph that was on screen. Kept whole, so Back shows it again: without it
     *  the Graph would fill in a concept there, and Back could never pass that stop. */
    term: { id: string; label: string } | null
  }
  const NAV_CAP = 50
  let navStack = $state<NavEntry[]>([])
  let navIndex = $state(-1)
  const canNavBack = $derived(navIndex > 0)
  const canNavForward = $derived(navIndex >= 0 && navIndex < navStack.length - 1)
  function navEq(a: NavEntry, b: NavEntry): boolean {
    return (
      a.mode === b.mode &&
      a.docId === b.docId &&
      a.graphId === b.graphId &&
      a.term?.id === b.term?.id &&
      sameCollection(a.collection, b.collection)
    )
  }
  // AD1 — window-level drag-drop. Tauri intercepts the OS drag before the DOM sees it, so this
  // is the only route to real paths; in a browser `watchDrops` subscribes to nothing and the
  // returned teardown is a no-op, so no branch is needed here.
  // AD2 — the review sheet. Opens itself when files arrive: a user who just dropped a folder
  // has already asked the question, so making them find a button would be a second ask.
  //
  // The staged paths are ALSO what keep the sheet mounted, so clearing them belongs to
  // `onClose`, never to `onAdded`: clearing on success unmounted the sheet before the outcome
  // (and the Undo button) could be seen. Caught by the AD3 live test, invisible to svelte-check.
  let reviewingAdd = $state(false)
  // T-007 (A8″): the sheet inspects through the engine, so it opens once the engine answers;
  // until then the staged papers wait and the status bar says so (PendingAddChip).
  $effect(() => {
    if (accept.pending.length > 0 && shell.status === 'ready') {
      reviewingAdd = true
      accept.engineGaveUp = false
    }
  })
  $effect(() => {
    if (accept.pending.length > 0 && shell.status === 'down') accept.engineGaveUp = true
  })

  $effect(() => watchDrops())

  // Ambient ingest watch. Runs for the app's whole life rather than being owned by whichever
  // screen started a run, because an ingest kicked off from the Manage files list — or from the CLI
  // against the same backend — is just as worth showing as one started from the add sheet.
  $effect(() => watchIngest())

  // When a run *finishes*, re-read what it changed. Everything that shows the corpus previously
  // refreshed on the 202 — i.e. before the run had indexed anything — so a just-added document was
  // absent from the grid and the chunk count was stale until something else happened to refresh
  // them. `lastSeenRun` is a plain `let`, not `$state`, so writing it here cannot re-trigger this
  // effect; only `completedRuns` is tracked.
  let lastSeenRun = 0
  $effect(() => {
    const n = ingestRun.completedRuns
    if (n <= lastSeenRun) return
    lastSeenRun = n
    void refreshDocuments()
    // The corpus size lives on `health`, and a first run can also finish the setup checklist.
    void refreshHealth()
  })

  $effect(() => {
    // Tracked reads (the deps): a change to any of these is a navigation.
    const entry: NavEntry = {
      mode: shell.mode,
      collection: libraryCollection,
      docId: libraryDocId,
      graphId: graph.selectedId,
      term: graph.offGraph,
    }
    // Untracked: reading/writing the stack here must not feed back into this effect.
    untrack(() => {
      const top = navStack[navIndex]
      if (top && navEq(top, entry)) return
      // The Graph filling in the concept it opens on is the same stop, not a second one.
      let base = navStack.slice(0, top && fillsGraphStop(top, entry) ? navIndex : navIndex + 1)
      base.push(entry)
      if (base.length > NAV_CAP) base = base.slice(base.length - NAV_CAP)
      navStack = base
      navIndex = base.length - 1
    })
  })
  // Replay through the real navigation functions so their side effects (lazy-loads, closing the
  // citation panel) fire; setting navIndex first means the observer sees the restored state already
  // matches navStack[navIndex] and does not re-record it.
  function applyNav(e: NavEntry): void {
    selectMode(e.mode)
    libraryCollection = e.collection
    libraryDocId = e.docId
    graph.selectedId = e.graphId
    graph.offGraph = e.term
  }
  function navBack(): void {
    if (navIndex <= 0) return
    navIndex -= 1
    applyNav(navStack[navIndex])
  }
  function navForward(): void {
    if (navIndex >= navStack.length - 1) return
    navIndex += 1
    applyNav(navStack[navIndex])
  }

  // Soft-delete is reversible, but there's no restore UI yet — confirm via an in-app dialog (not the
  // native window.confirm, which shows OS "localhost says" chrome) to avoid a mis-click.
  let pendingDeleteConvId = $state<string | null>(null)
  let deleteConvBusy = $state(false)
  function deleteConversation(sid: string): void {
    pendingDeleteConvId = sid
  }

  // Bulk delete from the sidebar's select mode. Same soft delete, one transaction — and the
  // confirmation names the export, because "the records are still in the database" is not a
  // restore path the user can act on and a file is.
  let pendingDeleteConvIds = $state<string[]>([])
  async function confirmDeleteConversations(): Promise<void> {
    const ids = pendingDeleteConvIds
    if (ids.length === 0) return
    deleteConvBusy = true
    try {
      await bulkUpdateConversations(ids, true)
      if (
        (viewing !== null && ids.includes(viewing)) ||
        (resumedHistory !== null && ids.includes(resumedHistory.session_id)) ||
        ids.includes(chat.sessionId)
      ) {
        newConversation()
      }
      await refreshConversations()
      pendingDeleteConvIds = []
    } catch (e) {
      console.error('bulk delete failed', e)
    } finally {
      deleteConvBusy = false
    }
  }
  async function confirmDeleteConversation(): Promise<void> {
    const sid = pendingDeleteConvId
    if (sid === null) return
    deleteConvBusy = true
    try {
      await updateConversationMeta(sid, { deleted: true })
      // If the deleted chat is the one on screen (viewed, resumed, or live), start fresh.
      if (viewing === sid || resumedHistory?.session_id === sid || chat.sessionId === sid) {
        newConversation()
      }
      await refreshConversations()
      pendingDeleteConvId = null
    } catch (e) {
      console.error('delete failed', e)
      // Leave the dialog open so the user can retry or cancel.
    }
    deleteConvBusy = false
  }

  // Readiness gate (PR-M4): the frozen sidecar unpacks ~1.5 GB and loads models before it accepts
  // requests. Poll /api/health until it answers — **without a deadline** (KI-39).
  //
  // This loop used to stop after 60 tries and set status 'down' for good, which made a slow first
  // launch indistinguishable from a broken install and unrecoverable without a relaunch. It now
  // backs off and keeps going; `startupPhase` only changes what the status bar SAYS. Timing and
  // thresholds are in the pure, tested `startup.ts`.
  //
  // The same loop runs again when a ready engine stops answering (`hadAnswered`): the window says the
  // engine was lost, keeps asking, and goes back to ready, re-reading its lists, when it returns.
  // One loop at a time: starting one ends the one before.
  let watching = 0
  function watchEngine(hadAnswered: boolean): void {
    const me = ++watching
    const cancelled = () => me !== watching
    const startedAt = Date.now()
    void (async () => {
      for (let attempt = 0; !cancelled(); attempt++) {
        try {
          const h = await askHealth()
          if (cancelled()) return
          if (isOpening(h)) {
            // The engine is there and its library is not open yet (ADR-062 choice 8). Provider
            // setup works from here on, so it is read at once; the rest waits for the library.
            const first = shell.opening === null
            shell.opening = h
            shell.status = h.status === 'repair' ? 'down' : 'connecting'
            shell.startupPhase = startupPhase(Date.now() - startedAt)
            if (first) void refreshSetup()
            if (h.status === 'repair') void showRepair()
            await new Promise((r) => setTimeout(r, OPENING_POLL_MS))
            continue
          }
          shell.opening = null
          shell.health = h
          shell.status = 'ready'
          shell.startupPhase = 'connecting' // reset, so a later drop-out starts its story afresh
          // A library switch that answered is done (ADR-061): no *Go back* for it any more.
          clearLibrarySwitch()
          switchAsked = null
          libraryOpened()
          void showRepair()
          void refreshSetup() // ADR-034 — what this install still needs, if anything
          void loadAccepts() // formats + limits the uploader states (security S-1/S-2)
          void refreshConversations()
          // The start screen's *Search in* needs the folder list and the document count even if
          // the user never opens the Library (A8a); so do the chat modes and the defaults.
          void refreshFolders()
          if (!library.loaded) void refreshDocuments()
          void loadModes()
          void loadDefaults(chat.turns.length === 0 && !setup.live && !resumedHistory)
          // Replace whatever the last session left on screen with the live lists.
          if (lastSession) {
            lastSession = false
            if (restoredDocuments) void refreshDocuments()
            if (restoredGraph || shell.mode === 'graph') void loadConceptGraph()
          }
          if (shell.mode === 'graph') void checkTaxonomyFields()
          return
        } catch {
          if (cancelled()) return
          shell.opening = null
          const phase = silentPhase(Date.now() - startedAt, hadAnswered)
          shell.startupPhase = phase
          // 'stalled' and 'lost' show the fault colour, but the loop does NOT end — if the backend
          // turns up at minute three, the app goes ready by itself.
          shell.status = phase === 'stalled' || phase === 'lost' ? 'down' : 'connecting'
          await new Promise((r) => setTimeout(r, backoffDelayMs(attempt)))
        }
      }
    })()
  }
  $effect(() => {
    untrack(() => watchEngine(false))
    return () => {
      watching++ // ends the loop
    }
  })

  // Is the ready engine still there? Asked every HEARTBEAT_MS while the window is in view, when it
  // comes back to the front, and when a turn fails. One that does not answer, or answers that its
  // library is opening again (a restarted engine), is lost: watchEngine takes over.
  async function checkEngine(): Promise<void> {
    if (shell.status !== 'ready') return
    try {
      const h = await askHealth()
      if (!isOpening(h)) {
        shell.health = h
        return
      }
    } catch {
      // not answering: lost, below
    }
    if (shell.status !== 'ready') return
    shell.status = 'down'
    shell.startupPhase = 'lost'
    watchEngine(true)
  }
  $effect(() => {
    const id = setInterval(() => {
      if (!document.hidden) void checkEngine()
    }, HEARTBEAT_MS)
    return () => clearInterval(id)
  })

  // A8a: a folder deleted after it was chosen stays in the choice and resolves to nothing; the
  // start screen's count and the chat line say so (ADR-025 F2). It is never dropped silently,
  // which would widen the search to whatever is left, or to the whole library.


  // Sample questions for the empty state — corpus-agnostic openers that run one-click on any
  // library. Picking one only prefills the existing composer (no turn sent, no new behavior); the
  // reader still presses Send. Kept generic because the corpus topics aren't known at this layer.
  const EMPTY_TURN =
    'No answer came back, and no reason with it. Settings → Getting started shows what the app still needs.'
  function useSample(q: string): void {
    chat.input = q
    chat.taEl?.focus()
  }

  // The answer under way, until its stream has ended. A stopped one is off the screen before that:
  // the engine may still be finishing a search, and it answers a chat one question at a time, so
  // the next question waits for `ended`.
  interface Run {
    turn: TurnState
    sid: string
    abort: AbortController
    ended: Promise<void>
  }
  let running: Run | null = null

  // *Send* and *Stop* share one place, so the second press of a double click would undo the first.
  const DOUBLE_PRESS_MS = 400
  let pressedAt = -DOUBLE_PRESS_MS
  function firstPress(): boolean {
    const now = performance.now()
    if (now - pressedAt < DOUBLE_PRESS_MS) return false
    pressedAt = now
    return true
  }

  function send(): void {
    const text = chat.input.trim()
    if (!text) return
    if (chat.sending) {
      chat.queue.push(queued(text))
      chat.input = ''
      resetComposer()
      return
    }
    // The engine cannot take it yet: keep it, say so, and send it when it can (the effect below).
    if (shell.status !== 'ready') {
      chat.waiting = true
      return
    }
    chat.waiting = false
    chat.input = ''
    resetComposer()
    askNow(text)
  }

  // The reader's own press: it jumps to the new turn, and the next question can be written.
  function askNow(text: string): void {
    opener.cancel() // a past chat arriving now would take the new question off the screen
    setPinned(true)
    ask(text)
    chat.taEl?.focus()
  }

  function ask(text: string): void {
    chat.paused = false
    chat.sending = true
    pressedAt = performance.now()
    const turn = chat.turns[chat.turns.push(newTurn(nextTurnId(), text)) - 1]
    const run: Run = { turn, sid: chat.sessionId, abort: new AbortController(), ended: Promise.resolve() }
    run.ended = answer(run, text, running?.ended ?? Promise.resolve())
    running = run
  }

  // The first queued question goes once nothing is in its way. Nobody pressed anything, so the page
  // does not jump and the keyboard stays where it is.
  $effect(() => {
    const next = goesNow(chat.queue, { status: shell.status, sending: chat.sending, paused: chat.paused })
    if (next) untrack(() => ask(unqueue(next.id)))
  })

  function unqueue(id: number): string {
    const text = chat.queue.find((q) => q.id === id)?.text ?? ''
    chat.queue = chat.queue.filter((q) => q.id !== id)
    return text
  }

  async function toBox(text: string): Promise<void> {
    chat.input = text
    await tick()
    autogrow()
    chat.taEl?.focus()
  }

  // The live chat's last question, again. One that left nothing behind is replaced; an answer that
  // was recorded stays, because the chat's memory and its record hold it.
  function takeBack(turn: TurnState): string {
    if (leftNothing(turn)) chat.turns = chat.turns.filter((t) => t.id !== turn.id)
    return turn.question
  }
  function resend(turn: TurnState): void {
    if (chat.sending || !firstPress()) return
    const text = takeBack(turn)
    if (shell.status === 'ready') askNow(text)
    else {
      chat.paused = false
      chat.queue.unshift(queued(text)) // it goes when the engine answers again
    }
  }

  // A question sent before the library was open goes once it is; emptying the box withdraws it.
  $effect(() => {
    if (!chat.waiting) return
    if (chat.input.trim() === '') chat.waiting = false
    else if (sendsNow(chat.waiting, shell.status, chat.input, chat.sending)) untrack(send)
  })

  async function answer(run: Run, text: string, before: Promise<void>): Promise<void> {
    const { turn, sid } = run
    try {
      await before
      const asked = shell.health?.model ?? ''
      if (turn.stopped) return // stopped while it waited: it was never sent
      // The start screen's mode and folders travel with every turn until the chat has a setup;
      // the backend stores them on the first and ignores them after (A8a).
      const modeId = setup.live ? null : setup.startModeId
      for await (const ev of streamChat(text, sid, chat.overrides, run.abort.signal, scopeFolderIds(), modeId)) {
        takeEvent(turn, ev, readStep)
      }
      noteAnswer(asked, turn)
      // A stream that ends with nothing said used to leave the question alone on screen.
      if (!turn.answer && !turn.result && !turn.error && !turn.stopped) turn.error = EMPTY_TURN
      // `/mode <name>` (G2): on an empty chat it sets the start screen's chip, and the reply
      // stays as the start screen's note rather than a turn; on a chat with turns it opens
      // *Continue in a new chat* prefilled with that mode.
      const offer = turn.result?.mode_offer
      if (offer?.action === 'set') {
        setup.startModeId = offer.mode_id
        savedNote = turn.answer.replace(/\*\*/g, '')
        chat.turns = chat.turns.filter((t) => t !== turn)
      } else if (offer?.action === 'continue') {
        openContinue(sid, setup.live, offer.mode_id)
      }
    } catch (e) {
      if (!turn.stopped) {
        turn.error = String(e)
        void checkEngine() // a failed turn may be the first sign the engine has gone
      }
    } finally {
      turn.streaming = false
      if (running === run) {
        running = null
        chat.sending = false
        chat.paused = turn.error !== null
      }
      // The finished turn is now persisted — refresh the sidebar so this chat appears/updates.
      void refreshConversations()
      // The first turn stored the chat's setup: read it back for the chat line.
      if (!setup.live && chat.turns.length > 0 && chat.sessionId === sid) void refreshLiveSetup(sid)
    }
  }

  // Evidence for the status bar's model dot. A reply no model wrote (a command, *evidence only*) says
  // nothing about it. After a failure a local server is asked at once.
  function noteAnswer(model: string, turn: TurnState): void {
    if (turn.error) {
      shell.lastAnswer = { model, ok: false }
      void refreshSetup()
    } else if ((turn.result?.usage.turn_output ?? 0) > 0) {
      shell.lastAnswer = { model, ok: true }
    }
  }

  // Queued questions belong to the chat they were written in.
  function clearQueue(): void {
    chat.queue = []
    chat.paused = false
  }

  function stopAnswer(): void {
    const run = running
    if (!run || !canStop(run.turn) || !firstPress()) return
    stopTurn(run.turn)
    chat.sending = false
    chat.taEl?.focus()
    // An engine that cannot be asked is hung up on, so the turn still ends.
    void stopChat(run.sid).catch(() => run.abort.abort())
  }

  function onKey(e: KeyboardEvent): void {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send()
    }
  }

  // A/B-compare (U6): retrieve the current question under the locked defaults and the session
  // override, and show the source-set diff. $0 (no LLM); the composer text is left intact.
  async function doCompare(): Promise<void> {
    const text = chat.input.trim()
    if (!text || chat.sending || chat.comparing) return
    chat.comparing = true
    chat.compareFailed = false
    try {
      chat.compareResult = await compareRetrieval(text, chat.overrides, scopeFolderIds())
      await tick()
      chat.compareEl?.scrollIntoView({ block: 'start' }) // read from its top, not from its end
    } catch (e) {
      console.error('compare failed', e)
      chat.compareFailed = true
    } finally {
      chat.comparing = false
    }
  }

  function resetTrial(): void {
    chat.overrides = {}
    chat.compareResult = null
    chat.compareFailed = false
    chat.taEl?.focus()
  }

  async function doExport(): Promise<void> {
    try {
      // Export the conversation on screen: the viewed past chat, else the live/resumed session.
      // The backend sources the transcript from the durable records by id, so both work.
      await exportConversation(viewing ?? chat.sessionId, false)
    } catch (e) {
      console.error('export failed', e)
    }
  }

  // Clear the conversation and start a fresh question (U4). Resets the on-screen chat.turns, any open
  // citation panel, the read-only view, and the composer — and mints a new chat.sessionId so the
  // backend doesn't thread the previous conversation's context into the next question. Session
  // chat.overrides (ADR-010) are left as-is: a deliberate sandbox setting, not conversation state.
  function newConversation(): void {
    if (chat.sending) return
    opener.cancel()
    chat.turns = []
    clearQueue()
    chat.activeCitation = null
    chat.compareResult = null
    viewing = null
    viewedConvo = null
    resumedHistory = null
    chat.input = ''
    resetComposer()
    resetTurnIds()
    chat.sessionId = freshSessionId()
    // A8a: the start screen opens from the New chat defaults, read again in case they changed.
    setup.live = null
    setup.carried = []
    savedNote = ''
    resetStart()
    void loadDefaults(true)
    setPinned(true)
    shell.sidebarOpen = false
    chat.taEl?.focus()
  }

  // *Continue in a new chat* (A8a, G3): the new chat is set up by the backend, which reads the
  // old chat's exchanges into its memory; the old chat is not changed.
  let continueBusy = $state(false)
  let continueError = $state('')
  async function submitContinue(): Promise<void> {
    const from = setup.continueFrom
    if (!from || continueBusy || chat.sending) return
    continueBusy = true
    continueError = ''
    try {
      const sid = freshSessionId()
      const res = await continueInNewChat(from, {
        session_id: sid,
        mode_id: setup.continueModeId,
        folder_ids: setup.continueFolders,
        carry: setup.continueCarry,
      })
      opener.cancel()
      chat.turns = []
      clearQueue()
      chat.activeCitation = null
      chat.compareResult = null
      viewing = null
      viewedConvo = null
      resumedHistory = null
      chat.input = ''
      resetComposer()
      resetTurnIds()
      chat.sessionId = res.session_id
      setup.live = res.setup
      setup.carried = res.carried
      closeContinue()
      setPinned(true)
      shell.sidebarOpen = false
      chat.taEl?.focus()
    } catch (e) {
      continueError = 'The new chat could not be started. Try again.'
      console.error('continue failed', e)
    } finally {
      continueBusy = false
    }
  }
  function startContinue(sessionId: string, from: ChatSetup | null): void {
    continueError = ''
    openContinue(sessionId, from)
  }

  // Continue a viewed past chat (fresh-context resume). Switch the live session to it: its chat.turns
  // become read-only reference above the composer, and new chat.turns thread to the same session_id
  // (so they append + persist). The backend session for this id starts empty — new questions are
  // standalone corpus queries, not a replay of the old conversation (memory is a later increment).
  function resumeConversation(): void {
    if (!viewedConvo || !viewing) return
    // A8a, open question 1: the chat's memory starts with its own exchanges (fitted by A5),
    // superseding the resume spec's decision 1. A failure leaves the memory empty, as before.
    const sid = viewing
    opener.cancel()
    forgetPlace(chatKey(sid)) // continuing starts at the end, not where the reading stopped
    void resumeChat(sid).catch((e) => console.error('resume failed', e))
    resumedHistory = viewedConvo
    setup.live = viewedConvo.setup
    setup.carried = []
    chat.sessionId = viewing
    viewing = null
    viewedConvo = null
    chat.turns = []
    clearQueue()
    resetTurnIds()
    chat.activeCitation = null
    chat.compareResult = null
    chat.input = ''
    resetComposer()
    setPinned(true)
    shell.sidebarOpen = false
    chat.taEl?.focus()
  }

  // Open a past conversation read-only (H2). Selecting the live chat returns to it; the live
  // chat's in-memory state is never destroyed by viewing an old one.
  // `at`, from a search inside the chats, is the turn to open it at; without it a chat opens where
  // the reader left it (useChatScroll).
  async function openConversation(sid: string, at: FoundAt | null = null): Promise<void> {
    shell.sidebarOpen = false
    chat.activeCitation = null
    forgetWords()
    if (sid === chat.sessionId) {
      backToCurrent()
    } else {
      const found = await opener.open(sid)
      if (!found) return
      chat.activeCitation = null
      viewedConvo = found
      viewing = sid
    }
    if (!at) return
    await tick() // drawn, and at the place it would have opened
    if (viewing === null) setPinned(false) // an answer being written must not pull the reader away
    if (chat.convoEl) showTurn(chat.convoEl, at)
  }

  function backToCurrent(): void {
    opener.cancel()
    viewing = null
    viewedConvo = null
    chat.activeCitation = null
  }

  // Tag families are a sidecar read, same inform-don't-block rule as documents. Glue: the list is
  // `keywords.svelte.ts`'s, the selection it re-points is the Library's facets (below).
  async function refreshFamilies(): Promise<void> {
    try {
      keywords.families = await listKeywordFamilies()
      familiesLoaded = true
      // PR-2.5 D5 — a family write changes what a facet *unit* is, so a live selection has to be
      // re-pointed or the grid silently empties behind a chip that still looks selectable. The
      // Manage view is opened from the overlay, i.e. exactly where a selection is live. Mapped
      // against the whole library, not the active collection, so an out-of-collection selection
      // survives (it must stay removable).
      libraryKeywords = remapSelection(
        libraryKeywords,
        familyCanonicalMap(keywords.families),
        library.list,
      )
    } catch {
      // keep the prior list
    }
  }

  // The families' counts include a person's keywords (ADR-078), so *Manage keywords* reads them again
  // when one was added or removed since.
  $effect(() => {
    if (!keywords.manageOpen || !keywords.countsStale) return
    keywords.countsStale = false
    void refreshFamilies()
  })

  // Glue over `folders.svelte.ts`: a deleted folder can't stay the Library's open collection
  // (navigation); the module then drops it as the Manage selection and writes.
  function leaveAndDeleteFolder(folderId: string): void {
    if (libraryCollection.kind === 'folder' && libraryCollection.value === folderId) {
      libraryCollection = { kind: 'all' }
    }
    deleteLibraryFolder(folderId)
  }

  // Switch between Chat and Library. Entering Library closes any open citation panel and lazy-loads
  // the document list once; the live chat's in-memory state is preserved across the switch.
  function selectMode(m: 'chat' | 'library' | 'graph'): void {
    // The Graph tab is hidden for 0.6 (core/features.ts). The tab is gone, but this function is
    // also the nav-history restore path (line ~373), so it is guarded here too: landing on a mode
    // with no way to leave it is the one failure a hidden tab can still cause.
    if (m === 'graph' && !GRAPH_TAB_ENABLED) m = 'chat'
    shell.mode = m
    shell.sidebarOpen = false
    chat.activeCitation = null
    if (m === 'chat' && folders.list.length === 0) void refreshFolders()
    if (m === 'library') {
      if (!library.loaded) void refreshDocuments()
      if (!familiesLoaded) void refreshFamilies()
      if (folders.list.length === 0) void refreshFolders()
    }
    if (m === 'graph') {
      // The ego panel resolves doc_ids → titles from the library list, so it must be loaded too.
      if (!library.loaded) void refreshDocuments()
      // Before the engine answers, a load would only fail; the readiness gate loads it then.
      if (!graphLoaded() && shell.status === 'ready') void loadConceptGraph()
      if (shell.status === 'ready') void checkTaxonomyFields()
    }
  }

  // Rail ↔ main sync (Decision 4a): selecting a collection makes it the grid's content and
  // returns to grid level; clicking a document anywhere drills the main pane into it.
  function selectCollection(c: LibraryCollection): void {
    libraryCollection = c
    libraryDocId = null
    shell.sidebarOpen = false
  }

  function openDocument(id: string, fromSimilar = false): void {
    if (fromSimilar) similarPressed(id)
    else similarOpenedElsewhere(id)
    libraryDocId = id
    library.openedFrom = null // the Library sets it, when a tile was the way in
    shell.sidebarOpen = false
  }

  // A paper of the sidebar's *Similar papers*: it opens, and the list stays (ADR-080).
  function openSimilar(id: string): void {
    openDocument(id, true)
  }

  // A paper's row under a folder in the sidebar. The Library is then in that folder, so going back
  // shows its documents; words left in the box would search the paper and hide the folders.
  function openFromFolder(folderId: string, id: string): void {
    libraryCollection = { kind: 'folder', value: folderId }
    libraryQuery = ''
    openDocument(id)
  }

  // A8b: a records answer's row opens what it names: a document or a folder in the Library, a
  // concept on the Graph tab (where the Graph tab is off, in Manage keywords).
  function openRecordItem(kind: 'document' | 'folder' | 'concept', id: string): void {
    if (kind === 'concept') {
      if (GRAPH_TAB_ENABLED) {
        selectMode('graph')
        selectGraphConcept(id)
      } else {
        manageConcept(id, '')
      }
      return
    }
    selectMode('library')
    if (kind === 'folder') selectCollection({ kind: 'folder', value: id })
    else openDocument(id)
  }

  // Global search (spec sub-item a). Opening refreshes both lists (inform-don't-block): documents
  // lazy-load only on entering the Library, so a chat-only user must still be able to find a paper.
  function openSearch(words = ''): void {
    // Over another window, the result would open behind it. The windows that only show something
    // give way to the search; one that asks something keeps the screen, and the press does nothing.
    const showing = [shell.showSettings, shell.showShortcuts, shell.showAbout, ingestRun.panelOpen, sourceOpen && !wideWindow]
    if (!allGiveWay(openCount(), showing)) return
    shell.showSettings = shell.showShortcuts = shell.showAbout = ingestRun.panelOpen = false
    if (!wideWindow) chat.activeCitation = null
    shell.appMenuOpen = false
    shell.searchQuery = words
    shell.searchOpen = true
    void refreshConversations()
    if (!library.loaded) void refreshDocuments()
  }
  function closeSearch(): void {
    rememberSearch()
    shell.searchOpen = false
  }
  // Reuse the existing entry points (spec A6): a chat opens in Chat mode, a document in Library
  // mode. selectMode already lazy-loads what each mode needs; opening a doc in chat mode shows
  // nothing. Close the overlay on select.
  function searchOpenChat(sid: string, at: FoundAt | null): void {
    closeSearch()
    if (shell.mode !== 'chat') selectMode('chat')
    void openConversation(sid, at)
  }
  function searchOpenDoc(id: string): void {
    closeSearch()
    if (shell.mode !== 'library') selectMode('library')
    openDocument(id)
  }

  // A chat citation asking to be shown in its source (ROADMAP 18). The chat side knows only a
  // `chunk_key`; the server turns that into a document and a page, because the key's shape is a
  // contract and a second copy of it in the client would rot.
  let sourceJump = $state<{ docId: string; page: number | null; passage: string; nonce: number } | null>(null)
  let sourceJumpNonce = 0

  async function openCitationInDocument(chunkKey: string): Promise<void> {
    const found = await locateChunk(chunkKey)
    // A chunk the store does not know cannot be shown anywhere; leaving the reader where they
    // are beats navigating them to an empty Library.
    if (!found) return
    chat.activeCitation = null
    if (shell.mode !== 'library') selectMode('library')
    openDocument(found.document_id)
    sourceJump = { docId: found.document_id, page: found.page, passage: chunkKey, nonce: ++sourceJumpNonce }
  }
  // At launch the question box takes focus, once, if nothing else has it: asking is what the app
  // opens for, and it took 29 presses of Tab to reach (interface review item 10).
  let launchFocused = false
  $effect(() => {
    const ta = chat.taEl
    if (launchFocused || !ta) return
    launchFocused = true
    const free = document.activeElement === null || document.activeElement === document.body
    if (shell.mode === 'chat' && free) ta.focus()
  })

  // Ctrl+2 leaves the focus nowhere (the chat box it was in is gone), and the arrow keys need a
  // document to start from: the first one in view takes it. Not when something already has it.
  function focusLibraryList(): void {
    const at = document.activeElement
    if (at !== null && at !== document.body) return
    const tiles = [...document.querySelectorAll<HTMLElement>('.library [data-doc]')]
    const inView = tiles.find((t) => t.getBoundingClientRect().bottom > 0 && t.getBoundingClientRect().top >= 0)
    ;(inView ?? tiles[0])?.focus({ preventScroll: true })
  }

  // Ctrl/⌘ F: the sidebar's box, which searches the open paper or filters the list. The sidebar is
  // brought back first when it is put away.
  function focusLibraryBox(): void {
    if (sidebarPrefs.collapsed && window.matchMedia('(min-width: 721px)').matches) toggleSidebarCollapsed()
    else if (!window.matchMedia('(min-width: 721px)').matches) shell.sidebarOpen = true
    void tick().then(() => {
      const box = document.querySelector<HTMLInputElement>('#library-box')
      box?.focus()
      box?.select()
    })
  }

  // The app's keys (interface review item 10; which press is which job, and when one is left alone,
  // is `lib/shell/keys.ts`). Cmd/Ctrl-K toggles the search overlay (spec A2) and Cmd/Ctrl-, Settings,
  // where most desktop apps keep them; preventDefault so the webview's own find bar or new window
  // never takes a press that is ours.
  function onGlobalKey(e: KeyboardEvent): void {
    if (e.defaultPrevented) return
    const action = keyAction(e, {
      typing: takesText(document.activeElement),
      overlay: openCount() > 0 || shell.appMenuOpen || document.querySelector('[role="menu"]') !== null,
      onLibrary: shell.mode === 'library',
      onDocument: shell.mode === 'library' && libraryDocId !== null,
      sidebarOver: shell.sidebarOpen,
    })
    if (action === null) return
    if (action === 'zoom-in' || action === 'zoom-out' || action === 'zoom-reset') {
      if (!canZoom()) return // in a browser its own zoom answers these keys
      e.preventDefault()
      changeZoom(action)
      return
    }
    e.preventDefault()
    if (e.repeat && !repeatsWhenHeld(action)) return
    if (action === 'search') {
      if (shell.searchOpen) closeSearch()
      else openSearch()
    } else if (action === 'settings') {
      shell.appMenuOpen = false
      if (shell.searchOpen) closeSearch()
      shell.showSettings = !shell.showSettings
    } else if (action === 'find') {
      focusLibraryBox()
    } else if (action === 'tab-chat') {
      selectMode('chat')
      void tick().then(() => chat.taEl?.focus())
    } else if (action === 'tab-library') {
      selectMode('library')
      void tick().then(focusLibraryList)
    } else if (action === 'tab-graph') selectMode('graph')
    else if (action === 'new-chat') {
      if (shell.mode !== 'chat') selectMode('chat')
      newConversation()
      // From another tab the composer mounts on the next render, not this one.
      void tick().then(() => chat.taEl?.focus())
    } else if (action === 'back') navBack()
    else if (action === 'forward') navForward()
    else if (action === 'close-sidebar') {
      const inIt = document.activeElement?.closest('.sidebar') != null
      shell.sidebarOpen = false
      // Focus goes back to what opened it, not nowhere.
      if (inIt) void tick().then(() => document.querySelector<HTMLElement>('.topbar .only-mobile')?.focus())
    }
    else if (action === 'leave-document') libraryBack()
  }

  // The two dialogs a tile's ⋯ menu opens (`documents.svelte.ts` holds their state and Edit
  // metadata's writes); each mounts while its document is still in the list.
  const editingDoc = $derived(
    library.editingId ? (library.list.find((d) => d.id === library.editingId) ?? null) : null,
  )
  const deletingDoc = $derived(
    library.deletingId ? (library.list.find((d) => d.id === library.deletingId) ?? null) : null,
  )
  // Safe-delete (ADR-014), glue: on confirm the source file goes to the Recycle Bin and the doc
  // leaves the library + index. If the open doc was deleted, drop back to its collection grid
  // (navigation), then re-fetch the list and the engine's health.
  // `deleteFile` is the choice the dialog just collected, per deletion — never a stored
  // preference (ADR-046 §2 replaced an unconditional rule with a per-deletion question, and
  // remembering the answer would quietly restore the rule).
  async function confirmDelete(deleteFile: boolean): Promise<void> {
    if (library.deletingId === null) return
    library.deleteBusy = true
    try {
      await deleteDocument(library.deletingId, deleteFile)
      if (libraryDocId === library.deletingId) libraryDocId = null
      await refreshDocuments()
      void refreshHealth()
      library.deletingId = null
    } catch {
      // e.g. the file couldn't be moved to the Recycle Bin — leave the dialog open, doc intact
    }
    library.deleteBusy = false
  }

  // Back walks one level up: doc → its collection's grid, then collection → All documents.
  function libraryBack(): void {
    if (libraryDocId !== null) libraryDocId = null
    else libraryCollection = { kind: 'all' }
  }

  // The 0-match escape (Decision 5a): widen to All documents, keeping the query.
  function searchAll(): void {
    libraryCollection = { kind: 'all' }
    libraryDocId = null
  }

  // Keyword facets: toggle one on/off (AND semantics), or clear the whole selection.
  function toggleKeywordFacet(value: string): void {
    libraryKeywords = libraryKeywords.includes(value)
      ? libraryKeywords.filter((k) => k !== value)
      : [...libraryKeywords, value]
  }
  /** A keyword pressed on a document's page: every document that has it. A form of a concept opens
   *  the concept, which is what the filter counts it under. */
  function showKeyword(word: string): void {
    libraryKeywords = [familyCanonicalOf.get(word.toLowerCase()) ?? word]
    libraryQuery = ''
    libPrefs.summaryOpen = false
    selectCollection({ kind: 'all' })
  }
  function clearKeywordFacets(): void {
    libraryKeywords = []
  }

  // Per-part re-ingest (ADR-048, ROADMAP 20/21, 121): the dialog's state, its four doors and its
  // report are in `lib/library/reingest.svelte.ts`. A re-run is a row of the indexing list, so the
  // watch on `completedRuns` above re-reads what it changed.

  // Tag-family curation (feature-tag-families.md, PR-1), glue over `keywords.svelte.ts`: a saved
  // write refetches the families, which re-points the facet selection (`refreshFamilies`). A
  // concept's name, forms and graph flag are what the graph counts through (ADR-018, ADR-054), so
  // every write but a create also drops the graph's latch: the graph's staleness is derived from
  // the live vocabulary at read time, so the next open re-reads it and names the concept the
  // graph is now behind on. Dropping the latch instead of refetching: paying for a fetch the user
  // may never look at is the wrong default. A deleted row may have been a concept too.
  async function afterFamilyWrite(write: Promise<boolean>, graphToo: boolean): Promise<void> {
    if (!(await write)) return
    await refreshFamilies()
    if (graphToo) invalidateGraph()
  }
  // A form's mark (ADR-054) replaces its row in place; it changes what the next build counts and
  // nothing the loaded graph shows, so the latch is dropped like the writes above.
  async function setFamilyFormBreadth(
    familyId: string,
    keyword: string,
    breadth: MemberBreadth,
  ): Promise<boolean> {
    const ok = await setFormBreadth(familyId, keyword, breadth)
    if (ok) invalidateGraph()
    return ok
  }
  async function acceptProposal(p: KeywordFamilyProposal): Promise<void> {
    await afterFamilyWrite(createFamily(p.canonical, p.members), false)
    dismissProposal(p.canonical)
  }
  // A concept's row there leads with the Graph's own count, so the graph is loaded with the view when
  // its tab has not been opened yet. Once per opening: the latch is not reactive, so a write made in
  // the view does not fetch it again.
  $effect(() => {
    if (keywords.manageOpen && shell.status === 'ready' && !graphLoaded()) untrack(() => void loadConceptGraph())
  })
  const graphDocCounts = $derived(
    graph.data ? new Map(graph.data.nodes.map((n) => [n.id, n.doc_ids.length])) : null,
  )

  // A write in the view drops the graph's latch (`invalidateGraph`), and the graph is re-read on
  // entering its tab. Closed over the Graph there is no entering: re-read it now, so the notice
  // naming what changed is there when the view goes away.
  function leaveManageKeywords(): void {
    closeManageKeywords()
    if (shell.mode === 'graph' && !graphLoaded() && shell.status === 'ready') void loadConceptGraph()
  }
</script>

<svelte:window onkeydown={onGlobalKey} onfocus={onWindowFocus} />

<!-- The chat-mode sidebar rail (Chat history), composed here like the graph rail below: the
     conversation list and its actions are App-owned, and the sidebar frame stays a dumb renderer. -->
{#snippet chatRail()}
  <ChatHistory
    conversations={conversations.list}
    conversationsLoaded={conversations.loaded}
    liveSessionId={chat.sessionId}
    viewingSessionId={viewing}
    openingSessionId={opening && !opening.failed ? opening.id : null}
    onNew={newConversation}
    onDefaults={() => {
      void loadDefaults(false)
      setup.defaultsOpen = true
    }}
    folders={folders.list}
    documents={library.list}
    onSelect={openConversation}
    onPin={pinConversation}
    onArchive={archiveConversation}
    onDelete={deleteConversation}
    onRename={renameConversation}
    onDeleteMany={(ids) => (pendingDeleteConvIds = ids)}
    onArchiveMany={archiveConversations}
  />
{/snippet}

<!-- What the Library's box finds with a paper open, composed here like the two rails. -->
{#snippet librarySearch()}
  {#if libraryDocId !== null}
    <SearchResults
      bind:this={searchResultsEl}
      docId={libraryDocId}
      query={libraryQuery}
      documents={library.list}
      onOpenDocument={openDocument}
      onPressLine={() => (shell.sidebarOpen = false)}
      onShowPapers={searchAll}
      onSearchInside={() => openSearch(libraryQuery.trim())}
    />
  {/if}
{/snippet}

<!-- The graph-mode sidebar rail. App composes it (data + selection are App-owned) and hands it to
     Sidebar as a snippet, so Sidebar stays a dumb renderer without ~8 more graph props. -->
{#snippet graphRail()}
  <ConceptIndex
    nodes={graph.data?.nodes ?? []}
    gaps={graph.data?.gaps ?? []}
    selectedId={graph.selectedId}
    bind:showUnderConnected={graph.showUnderConnected}
    loading={graph.loading || (shell.status !== 'ready' && !graph.data)}
    built={graph.data !== null}
    graphError={graph.error}
    onSelectConcept={selectGraphConcept}
    offGraphId={graph.offGraph?.id ?? null}
    onSelectOffGraph={selectOffGraphConcept}
  />
{/snippet}

<div class="app" class:collapsed={sidebarPrefs.collapsed} style="--sidebar-width: {sidebarPrefs.width}px">
  <!-- AD1: the drop target is the whole window, because a user dragging a paper has no reason to
       aim. It is presentational only — `accept.dragging` is driven by tauri://drag-enter/leave and
       never appears in a browser, where those events do not exist. -->
  {#if accept.dragging}
    <div class="dropveil" aria-hidden="true">
      <div class="dropcard">
        <Icon name="plus" size={22} />
        <strong>Drop to add documents</strong>
        {#if accept.accepts}
          <span>{formatLine(accept.accepts.extensions)}</span>
          <span>{limitLine(accept.accepts)}</span>
        {/if}
      </div>
    </div>
  {/if}
  <!-- Unified top toolbar (browser-chrome shell): one bar across the whole window carrying the app
       menu, sidebar toggle, back/forward, brand, the mode tabs, and search/settings — the pattern
       replaces the old split of mode-pills-in-sidebar + actions-in-header. -->
  <Topbar
    canBack={canNavBack}
    canForward={canNavForward}
    onNavBack={navBack}
    onNavForward={navForward}
    onSelectMode={selectMode}
    onOpenSearch={() => openSearch()}
    exportDisabled={viewing === null && resumedHistory === null && chat.turns.length === 0}
    onExport={doExport}
  />

  <!-- AD1 ends here on purpose: files are STAGED, never applied. The review sheet that turns
       these into per-file verdicts is AD2, and copy/register/index is AD3. Showing the count and
       the names (rather than a disabled "Continue") keeps this build node honest — it reports
       exactly what it can do. -->
  {#if accept.pending.length > 0}
    <div class="staged" role="status">
      <Icon name="file-text" size={15} />
      <strong>{summarise(accept.pending)}</strong>
      <span class="stagednames">
        {previewNames(accept.pending).join(' · ')}
        {#if remainderLabel(accept.pending)}<em>{remainderLabel(accept.pending)}</em>{/if}
      </span>
      <button class="stagedreview" onclick={() => (reviewingAdd = true)} type="button" use:tooltip={'Go through these files one by one before anything is added'}>Review…</button>
      <button class="stagedclear" onclick={clearPending} type="button" use:tooltip={'Forget these files: nothing was added, and the files themselves are not touched'}>Don’t add</button>
    </div>
  {/if}

  <!-- AD1 entry. Mounted at the root, not inside the Library pane, because the same dialog is
       reachable from the app menu — and it must survive a mode switch mid-choice. -->
  {#if accept.chooser}
    <AddDocumentsChooser />
  {/if}

  {#if reviewingAdd && accept.pending.length > 0}
    <AddDocumentsReview
      paths={accept.pending}
      referenceRoots={accept.referenceRoots}
      onClose={() => {
        reviewingAdd = false
        clearPending()
      }}
      onAdded={() => {
        void refreshDocuments()
        void refreshHealth()
      }}
    />
  {/if}

  <div class="below">
  <Sidebar
    mode={shell.mode}
    documents={library.list}
    folders={folders.list}
    {libraryCollection}
    bind:libraryQuery
    paperId={libraryDocId}
    {librarySearch}
    onSearchKey={(e) => searchResultsEl?.onKey(e) ?? false}
    open={shell.sidebarOpen}
    {chatRail}
    {graphRail}
    onSelectCollection={selectCollection}
    onOpenPaper={openFromFolder}
    onOpenSimilar={openSimilar}
    onOpenTaxonomy={taxonomyDoors() ? () => openTaxonomyView() : null}
    onClose={() => (shell.sidebarOpen = false)}
  />
  <div
    class="resizer"
    role="separator"
    aria-orientation="vertical"
    aria-label="Resize sidebar"
    onpointerdown={startSidebarResize}
  ></div>

  <div class="content">
    <div class="viewport" class:docked={sourceDocked}>
    <main bind:offsetWidth={mainWidth} style:--page-side="calc({pageSide}px + 1rem)">
      {#if lastSession && shell.status !== 'ready'}
        <p class="last-session" role="status">
          {snapshotLine(shell.opening, trouble?.title ?? null)}
        </p>
      {/if}
      {#if shell.mode === 'library'}
        <Library
          {sourceJump}
          documents={library.list}
          documentsLoaded={library.loaded}
          {visibleDocs}
          {facetList}
          {keywordsOf}
          {openDoc}
          {folderNames}
          {libraryCollection}
          {libraryDocId}
          {libraryQuery}
          {libraryKeywords}
          folders={folders.list}
          onLibraryBack={libraryBack}
          onOpenDocument={openDocument}
          onFilterKeyword={showKeyword}
          onSearchAll={searchAll}
          onSelectCollection={selectCollection}
          onSetDocId={(id) => (libraryDocId = id)}
          onToggleKeywordFacet={toggleKeywordFacet}
          onClearKeywordFacets={clearKeywordFacets}
          onOpenKeywordFilter={() => (keywordFilterOpen = true)}
        />
      {:else if shell.mode === 'graph'}
        <Graph
          graph={graph.data}
          loading={graph.loading || (shell.status !== 'ready' && !graph.data)}
          error={graph.error}
          documents={library.list}
          rebuildState={graph.rebuildState}
          selectedId={graph.selectedId}
          chosenId={graph.chosenId}
          showUnderConnected={graph.showUnderConnected}
          onRebuild={rebuildGraph}
          onOpenDocument={(id) => {
            selectMode('library')
            openDocument(id)
          }}
          onManageConcept={manageConcept}
          onCurateVocabulary={curateVocabulary}
          onPlaceConcept={taxonomyDoors() ? (id) => openTaxonomyView(id) : null}
          onSelectConcept={selectGraphConcept}
          loadPresence={getConceptPresence}
          offGraphConcept={graph.offGraph}
          onOpenPassage={(key) => void openCitationInDocument(key)}
        />
      {:else}
        <Chat
          {viewing}
          {viewedConvo}
          {resumedHistory}
          {openingChat}
          onRetryOpening={() => {
            if (opening) void openConversation(opening.id)
          }}
          onDismissOpening={opener.cancel}
          folders={folders.list}
          {libraryCount}
          modes={setup.modes}
          bind:startModeId={setup.startModeId}
          bind:startFolders={setup.startFolders}
          {startNotice}
          {savedNote}
          liveSetup={setup.live}
          carried={setup.carried}
          onSend={() => firstPress() && send()}
          onStop={stopAnswer}
          onResend={resend}
          onEditTurn={(t) => void toBox(takeBack(t))}
          onEditQueued={(id) => void toBox(unqueue(id))}
          onRemoveQueued={(id) => {
            unqueue(id)
            chat.taEl?.focus()
          }}
          onSendQueued={() => {
            if (chat.queue.length > 0 && !chat.sending) askNow(unqueue(chat.queue[0].id))
          }}
          {onKey}
          onCompare={doCompare}
          onResetTrial={resetTrial}
          onUseSample={useSample}
          onResume={resumeConversation}
          onBackToCurrent={backToCurrent}
          onMakeDefault={() => void makeStartDefault()}
          onContinueNew={startContinue}
          onOpenChat={(sid) => void openConversation(sid)}
          onOpenRecord={openRecordItem}
          onOpenLibrary={(c) => {
            selectMode('library')
            selectCollection(c)
          }}
        />
      {/if}
    </main>
    {#if sourceDocked}
      <SourcePanel
        docked
        sources={activeSources}
        onClose={() => (chat.activeCitation = null)}
        onOpenInDocument={openCitationInDocument}
      />
    {/if}
    </div>
  </div>
  </div>

  <StatusBar />
</div>

{#if ingestRun.panelOpen}
  <Indexing />
{/if}

{#if switchAsked !== null && shell.status !== 'ready' && (shell.startupPhase === 'stalled' || trouble !== null || shell.opening?.status === 'repair')}
  <LibrarySwitchFailed asked={switchAsked} onDismiss={() => (switchAsked = null)} />
{/if}

{#if trouble && shell.engine && shell.troubleClosed !== trouble.title}
  <EngineTrouble
    engine={shell.engine}
    {trouble}
    onClose={() => (shell.troubleClosed = trouble.title)}
  />
{/if}

{#if shell.showSettings}
  <Settings
    onClose={() => (shell.showSettings = false)}
    onCorpusChanged={refreshHealth}
    bind:overrides={chat.overrides}
  />
{/if}

{#if shell.showShortcuts}
  <KeyboardShortcuts onClose={() => (shell.showShortcuts = false)} />
{/if}

{#if shell.showAbout}
  <About
    chunks={shell.health?.chunk_count ?? null}
    model={shell.health?.model ?? null}
    embedding={shell.health?.embedding_model ?? null}
    version={shell.health?.version ?? null}
    onClose={() => (shell.showAbout = false)}
  />
{/if}

{#if sourceOpen && !wideWindow}
  <SourcePanel
    sources={activeSources}
    onClose={() => (chat.activeCitation = null)}
    onOpenInDocument={openCitationInDocument}
  />
{/if}

{#if editingDoc}
  <EditMetadata
    doc={editingDoc}
    onSave={saveMetadata}
    onReset={resetMetadata}
    onClose={closeEditMetadata}
  />
{/if}

{#if deletingDoc}
  <DeleteDocument
    doc={deletingDoc}
    busy={library.deleteBusy}
    onConfirm={confirmDelete}
    onClose={closeDeleteDocument}
  />
{/if}

{#if pendingDeleteConvId !== null}
  <ConfirmDialog
    title="Delete this conversation?"
    body="It is removed from your history; the underlying records are kept."
    confirmLabel="Delete"
    busy={deleteConvBusy}
    onConfirm={confirmDeleteConversation}
    onClose={() => (pendingDeleteConvId = null)}
  />
{/if}

{#if pendingDeleteConvIds.length > 0}
  <ConfirmDialog
    title="Delete {pendingDeleteConvIds.length} conversation{pendingDeleteConvIds.length === 1
      ? ''
      : 's'}?"
    body="They are removed from your history; the underlying records are kept. To keep a readable copy, export your history from Settings first."
    confirmLabel="Delete {pendingDeleteConvIds.length}"
    busy={deleteConvBusy}
    onConfirm={confirmDeleteConversations}
    onClose={() => (pendingDeleteConvIds = [])}
  />
{/if}

{#if library.addKeywordOpen}
  <AddKeyword />
{/if}

{#if keywordFilterOpen}
  <FilterByKeyword
    facets={facetList}
    own={ownFacets}
    docCounts={facetDocCounts}
    previewDocs={visibleDocs}
    selectedCount={libraryKeywords.length}
    families={keywords.families}
    onToggle={toggleKeywordFacet}
    onClear={clearKeywordFacets}
    onClose={() => (keywordFilterOpen = false)}
  />
{/if}

{#if setup.defaultsOpen}
  <NewChatDefaults
    modes={setup.modes}
    folders={folders.list}
    {libraryCount}
    defaults={setup.defaults}
    onSave={saveDefaultsFromWindow}
    onClose={() => (setup.defaultsOpen = false)}
  />
{/if}

{#if setup.continueFrom !== null}
  <ContinueInANewChat
    modes={setup.modes}
    folders={folders.list}
    {libraryCount}
    bind:modeId={setup.continueModeId}
    bind:choice={setup.continueFolders}
    bind:carry={setup.continueCarry}
    busy={continueBusy}
    error={continueError}
    onContinue={() => void submitContinue()}
    onClose={closeContinue}
  />
{/if}

{#if folders.manageOpen}
  <ManageFolders
    folders={folders.list}
    documents={library.list}
    selectedId={folders.manageId}
    initialDocQuery={folders.manageQuery}
    error={folders.error}
    onCreate={createLibraryFolder}
    onRename={renameLibraryFolder}
    onDelete={leaveAndDeleteFolder}
    onAddDocuments={addDocsToFolder}
    onRemoveDocument={removeDocFromFolder}
    onSelect={(id) => (folders.manageId = id)}
    onClose={closeManageFolders}
  />
{/if}

{#if folders.makeOf !== null}
  <MakeFolder />
{/if}

{#if rerun.targets !== null}
  <RerunIngestion
    documentIds={rerun.targets}
    label={rerun.label}
    preselected={rerun.parts}
    onClose={closeRerun}
  />
{/if}

{#if rerunReport.open !== null}
  <RerunReport report={rerunReport.open} onClose={closeRerunReport} />
{/if}

{#if keywords.manageOpen}
  <ManageKeywords
    families={keywords.families}
    focusId={keywords.focusId}
    openOnConcepts={keywords.onConcepts}
    {allKeywords}
    keywordDocCounts={rawKeywordDocCounts}
    graphDocs={graphDocCounts}
    proposals={keywords.proposals}
    detecting={keywords.detecting}
    detectError={keywords.detectError}
    onCreate={(canonical, members) => afterFamilyWrite(createFamily(canonical, members), false)}
    onRename={(id, canonical) => afterFamilyWrite(renameFamily(id, canonical), true)}
    onSetOnGraph={(id, include) => afterFamilyWrite(setFamilyOnGraph(id, include), true)}
    onAddMember={(id, keyword) => afterFamilyWrite(addFamilyMemberKeyword(id, keyword), true)}
    onRemoveMember={(id, keyword) => afterFamilyWrite(removeFamilyMemberKeyword(id, keyword), true)}
    onSetBreadth={setFamilyFormBreadth}
    previewDelete={previewFamilyDeletion}
    onDelete={(id) => afterFamilyWrite(deleteFamily(id), true)}
    onDetect={runDetectFamilies}
    onAcceptProposal={acceptProposal}
    onDismissProposal={dismissProposal}
    onClose={leaveManageKeywords}
  />
{/if}

{#if shell.searchOpen}
  <GlobalSearch
    bind:query={shell.searchQuery}
    results={searchResults}
    documents={library.list}
    onSelectChat={searchOpenChat}
    onSelectDoc={searchOpenDoc}
    onOpenPassage={(key) => {
      shell.searchOpen = false
      void openCitationInDocument(key)
    }}
    onClose={closeSearch}
  />
{/if}

{#if taxonomy.open}
  <Taxonomy
    view={taxonomy.view}
    fieldDetail={taxonomy.fieldDetail}
    proposals={taxonomy.proposals}
    loading={taxonomy.loading}
    error={taxonomy.error}
    documents={library.list}
    concepts={taxonomy.concepts}
    focusConceptId={taxonomy.focusConceptId}
    onSelectField={selectTaxonomyField}
    onAddEdge={taxonomyAddEdge}
    onRemoveEdge={taxonomyRemoveEdge}
    onAttachDocument={taxonomyAttachDocument}
    proposalsLoading={taxonomy.proposalsLoading}
    proposalsFailed={taxonomy.proposalsFailed}
    reviewing={taxonomy.reviewing}
    onReviewProposal={reviewProposal}
    onMoreProposals={moreProposals}
    onClose={closeTaxonomy}
  />
{/if}

<style>
  .app {
    display: flex;
    flex-direction: column;
    height: 100vh;
  }
  /* The window below the full-width toolbar: sidebar │ resizer │ content. Positioned so the mobile
     off-canvas drawer anchors here (below the toolbar) rather than over it. */
  .below {
    flex: 1;
    min-height: 0;
    display: flex;
    position: relative;
  }
  /* Drag handle between the sidebar and the content — a thin hit area with a hover cue. */
  .resizer {
    flex: none;
    width: 5px;
    margin-left: -3px;
    cursor: col-resize;
    background: transparent;
    z-index: 5;
    transition: background 0.15s ease;
  }
  .resizer:hover,
  .resizer:active {
    background: var(--accent);
    opacity: 0.5;
  }
  @media (max-width: 720px) {
    .resizer {
      display: none;
    }
  }
  /* Collapsed sidebar — desktop only. The toolbar keeps the mode tabs + search reachable, so
     collapsing simply hides the rail + its handle (no mini-rail needed). The min-width guard
     leaves the mobile off-canvas drawer untouched. */
  @media not all and (max-width: 720px) {
    .app.collapsed :global(.sidebar) {
      display: none;
    }
    .app.collapsed .resizer {
      display: none;
    }
  }
  .content {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .viewport {
    flex: 1;
    min-height: 0;
    display: flex;
    justify-content: center;
    overflow: hidden;
  }
  /* ---- AD1 accept surface ---- */
  .dropveil {
    position: fixed;
    inset: 0;
    z-index: 60;
    display: flex;
    align-items: center;
    justify-content: center;
    background: color-mix(in srgb, var(--bg) 78%, transparent);
    pointer-events: none;
  }
  .dropcard {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.4rem;
    padding: 2rem 3rem;
    border: 2px dashed var(--accent);
    border-radius: 12px;
    background: var(--bg);
    color: var(--accent);
    box-shadow: var(--shadow-2);
  }
  .dropcard span {
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .staged {
    flex: none;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 0.7rem;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
    font-size: var(--text-sm);
  }
  .stagednames {
    color: var(--fg-2);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .stagednames em {
    font-style: normal;
    opacity: 0.75;
  }
  .stagedreview {
    margin-left: auto;
    flex: none;
    background: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 0.2rem 0.8rem;
    font: inherit;
    font-size: var(--text-meta);
    color: var(--accent-fg);
    cursor: pointer;
  }
  .stagedclear {
    flex: none;
    background: none;
    border: 1px solid var(--control-border);
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font: inherit;
    font-size: var(--text-meta);
    color: var(--fg-2);
    cursor: pointer;
  }
  /* All the width there is, less the source column when it is docked (the viewport's last item).
     The column's own width is `--page-side`'s (lib/shell/column.ts). */
  main {
    flex: 1 1 auto;
    min-width: 0;
    height: 100%;
    display: flex;
    flex-direction: column;
    padding: 0 var(--page-side);
  }
  /* The last session's lists on screen before the engine answers (lib/core/lastSession.ts). */
  .last-session {
    margin: 0 0 0.75rem;
    padding: 0.45rem 0.75rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--fg-2);
    font-size: var(--text-md);
  }


</style>
