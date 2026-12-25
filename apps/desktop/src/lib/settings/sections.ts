// The pages of the Settings window: their names, their order and groups in the list on its left,
// and what the search box finds in each.
//
// A page holds one subject, and the group says which part of the app it is about, so a setting is
// looked for in one place. Engines (which model answers, which programs may read) sit apart from
// the library and from how an answer is assembled: those pages work before a library is open.
//
// Pure and data-only on purpose, so `node --test` reaches it. `screens/settings/Settings.svelte`
// owns which component draws a page; this owns what the pages *are*.

export type SettingsSectionId =
  | 'setup'
  | 'documents'
  | 'storage'
  | 'spacing'
  | 'models'
  | 'programs'
  | 'answers'
  | 'general'
  | 'updates'

export interface SettingsSection {
  readonly id: SettingsSectionId
  /** The small heading it sits under in the list; `null` for the page above every group. */
  readonly group: string | null
  readonly label: string
  /** Icon name from `shell/Icon.svelte`. Literal-typed via `as const` below, so a name that
   *  icon set does not have fails `svelte-check` at the `<Icon>` call rather than at runtime. */
  readonly icon: string
  /** One line under the page's title: what the page is *for*, so a person who guessed wrong
   *  finds out here instead of by reading every control in it. */
  readonly blurb: string
}

export const SETTINGS_SECTIONS = [
  {
    id: 'setup',
    group: null,
    label: 'Getting started',
    icon: 'square-check-big',
    blurb: 'The two things Provenote needs, and the page that sets up each one.',
  },
  {
    id: 'documents',
    group: 'Library',
    label: 'Documents',
    icon: 'file-text',
    blurb: 'The folder your documents are kept in, and which of its files are indexed.',
  },
  {
    id: 'storage',
    group: 'Library',
    label: 'Storage',
    icon: 'archive',
    blurb: 'Which library is open, how to repair it, what it holds and how much disk it takes.',
  },
  {
    id: 'spacing',
    group: 'Library',
    label: 'Letter spacing',
    icon: 'book-open-text',
    blurb: 'The letter-spaced words you chose to keep as they were extracted, or to space your own way.',
  },
  {
    id: 'models',
    group: 'AI',
    label: 'Provider & model',
    icon: 'message-square',
    blurb: 'Which model writes the answers, where your text goes, and who bills.',
  },
  {
    id: 'programs',
    group: 'AI',
    label: 'MCP',
    icon: 'waypoints',
    blurb: 'MCP is how another AI program on this computer reads your library. Off until you turn it on.',
  },
  {
    id: 'answers',
    group: 'Answers',
    label: 'Retrieval',
    icon: 'search',
    blurb: 'How an answer is put together from your library.',
  },
  {
    id: 'general',
    group: 'App',
    label: 'General',
    icon: 'settings',
    blurb: 'How the app looks, your chat history, and the log for reporting a problem.',
  },
  {
    id: 'updates',
    group: 'App',
    label: 'Updates',
    icon: 'download',
    blurb: 'Whether a newer version exists. Provenote never downloads or installs one itself.',
  },
] as const satisfies readonly SettingsSection[]

/** The list as it is drawn: the pages in order, cut where the group changes. */
export function sectionGroups(): { group: string | null; sections: (typeof SETTINGS_SECTIONS)[number][] }[] {
  const out: { group: string | null; sections: (typeof SETTINGS_SECTIONS)[number][] }[] = []
  for (const s of SETTINGS_SECTIONS) {
    const last = out[out.length - 1]
    if (last && last.group === s.group) last.sections.push(s)
    else out.push({ group: s.group, sections: [s] })
  }
  return out
}

/** One thing the search box can find. `anchor` is the `data-set` of the row that holds it. */
export interface SettingEntry {
  readonly page: SettingsSectionId
  readonly anchor: string
  readonly label: string
  /** Other words a person may look for it by. */
  readonly words: string
}

export const SETTING_ENTRIES: readonly SettingEntry[] = [
  { page: 'documents', anchor: 'folder', label: 'Documents folder', words: 'library source path browse location files' },
  { page: 'documents', anchor: 'index', label: 'Index the folder', words: 're-index reindex ingest scan import run' },
  { page: 'documents', anchor: 'files', label: 'Manage files', words: 'selective indexing exclude include status changed new missing rescan' },
  { page: 'storage', anchor: 'library', label: 'Open another library', words: 'switch folder data home location path own' },
  { page: 'storage', anchor: 'repair', label: 'Repair', words: 'damaged broken corrupt check rebuild library index reset settings recover set aside' },
  { page: 'storage', anchor: 'contents', label: 'Documents and chunks', words: 'corpus count how many' },
  { page: 'storage', anchor: 'search-model', label: 'Search model', words: 'embedding embeddings vectors bge find passages' },
  { page: 'storage', anchor: 'disk', label: 'Disk space', words: 'storage size gigabytes memory' },
  { page: 'storage', anchor: 'keyword-index', label: 'Keyword index', words: 'rebuild bm25 exact terms search broken' },
  { page: 'spacing', anchor: 'spacing', label: 'Letter-spacing ignore list', words: 'spaced words runs extraction keep remove' },
  { page: 'models', anchor: 'answering', label: 'Answering with', words: 'model engine in use current llm billing' },
  { page: 'models', anchor: 'providers', label: 'Providers', words: 'api key claude anthropic ollama local server openai openai-compatible cloud model llm' },
  { page: 'programs', anchor: 'mcp', label: 'Let AI programs read this library', words: 'ai programs mcp server token endpoint connect conversations tools' },
  { page: 'answers', anchor: 'topk', label: 'Top-K', words: 'passages sources number sandbox trial' },
  { page: 'answers', anchor: 'synthesis', label: 'Synthesis mode', words: 'ai human written answer passages only sandbox trial' },
  { page: 'answers', anchor: 'multi-query', label: 'Multi-query expansion', words: 'sandbox trial extra call rephrase' },
  { page: 'answers', anchor: 'evidence', label: 'Reviewer evidence', words: 'characters sandbox trial check' },
  { page: 'answers', anchor: 'chips', label: 'Contested and superseded chips', words: 'answer epistemics markers experimental' },
  { page: 'answers', anchor: 'locked', label: 'Locked defaults', words: 'engine embeddings candidate pool weights chunk size parent child overlap' },
  { page: 'general', anchor: 'theme', label: 'Theme', words: 'dark light system appearance display colour color' },
  { page: 'general', anchor: 'history', label: 'Export all conversations', words: 'chat history markdown backup save delete' },
  { page: 'general', anchor: 'log', label: 'Log', words: 'report problem bug error crash engine file folder' },
  { page: 'updates', anchor: 'version', label: 'Version and Check now', words: 'update new release upgrade' },
  { page: 'updates', anchor: 'auto-check', label: 'Check for updates automatically', words: 'daily github background' },
]

/** What the search box shows for a query: the settings whose name or words start with every word
 *  typed, those matched by name first. Empty for an empty query. A page's name finds all of it. */
export function findSettings(query: string): SettingEntry[] {
  const typed = words(query)
  if (typed.length === 0) return []
  const hits = (text: string): boolean => {
    const have = words(text)
    return typed.every((t) => have.some((w) => w.startsWith(t)))
  }
  const named = SETTING_ENTRIES.filter((e) => hits(e.label))
  const other = SETTING_ENTRIES.filter((e) => !named.includes(e) && hits(`${pageLabel(e.page)} ${e.label} ${e.words}`))
  return [...named, ...other]
}

const words = (s: string): string[] => s.toLowerCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean)

export function pageLabel(id: SettingsSectionId): string {
  return SETTINGS_SECTIONS.find((s) => s.id === id)?.label ?? id
}

// Which page does the job a Getting started row reports, by the step's id in `/api/setup`.
const STEP_SECTIONS: Record<string, SettingsSectionId> = {
  provider: 'models',
  documents: 'documents',
}

/** The link on a Getting started row: the page that does that step's job, under the page's own
 *  name (a view has one name, GLOSSARY U-001). `null` for a step with no page. */
export function stepLink(stepId: string): { section: SettingsSectionId; label: string } | null {
  const section = STEP_SECTIONS[stepId]
  const target = SETTINGS_SECTIONS.find((s) => s.id === section)
  return target ? { section: target.id, label: `${target.label} →` } : null
}

/** Which page the window opens on.
 *
 * Setup wins whenever it has something outstanding: on a fresh install it is the only page
 * that matters (ADR-034), and landing anywhere else would bury the one thing standing between the
 * user and a working app. Its two rows hold no form, so each is one click from the page that does
 * the job. It is decided from state the shell has *already* loaded, so the window opens on the
 * right page rather than opening on one and jumping to another.
 *
 * A run in flight outranks it. Documents is where a run shows, and a first run is exactly when setup
 * still has steps left, so reopening mid-run would otherwise land on a page that does not show it. */
export function initialSection(
  outstandingSetupSteps: number,
  indexing: boolean = false,
): SettingsSectionId {
  if (indexing) return 'documents'
  return outstandingSetupSteps > 0 ? 'setup' : 'documents'
}

/** The badge on a page's name, or `null` for no badge.
 *
 * Only setup carries one, and only while it is incomplete — a badge that is always there is
 * decoration, and a user learns to stop seeing it. */
export function sectionBadge(
  id: SettingsSectionId,
  outstandingSetupSteps: number,
): string | null {
  if (id !== 'setup' || outstandingSetupSteps <= 0) return null
  return String(outstandingSetupSteps)
}
