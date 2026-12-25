// The allow-lists of the style checks in ui-rules.test.ts (ADR-063, *Enforced by*). An entry is a
// file (its path from src/), how many times it breaks the check's rule, and why that is allowed.
//
// A ratchet entry holds the count measured on 2026-11-06 and the piece of ROADMAP 110 that brings
// it down; an exception holds a reason of its own, also written in a comment where it lives
// (ADR-063 choice 8). A count may only fall. The check fails when a file goes over its entry (a
// new break: fix it, do not raise the number) and when it goes under (lower the entry, or delete
// it at zero, so the list stays the truth). Check 1 is exceptions only since piece (b), check 2
// is empty since piece (c), check 3 is empty and check 4 is the frame alone since piece (d).
//
// Measured with the scanner in ui-rules.test.ts, which reads a tag past an arrow function's `=>`
// (ADR-063's regex counts of 2026-11-06 did not, and missed 47 button titles) and counts named
// colours too (`green`, `gray`).

export interface Allowed {
  count: number
  why: string
}

const MENU_ROW =
  "a menu row (`.menuitem.danger`), not a button bar: the WAI-ARIA menu pattern keeps its rows' look; red names the act and a confirm follows"
const GAP_TONE = "a gap's severity (GAP_META's `tone`) on a badge, a note or a node's dot, not a button"
const ICON_DANGER =
  'icon-only danger buttons in a dense row (`.iconbtn.danger`): red at rest, named by their aria-label'

/** Check 1: class names `.primary`, `.ghost`, `.danger` a component defines for itself (0 to 3
 *  per file). 28 files, 48 names on 2026-11-06; after piece (b), only these exceptions. */
export const LOCAL_BUTTON_CLASSES: Record<string, Allowed> = {
  'screens/chat/ChatHistory.svelte': { count: 1, why: MENU_ROW },
  'screens/library/DocumentGrid.svelte': { count: 1, why: MENU_ROW },
  'screens/graph/ConceptIndex.svelte': { count: 1, why: GAP_TONE },
  'screens/graph/ConceptPanel.svelte': { count: 1, why: GAP_TONE },
  'screens/graph/GapList.svelte': { count: 1, why: GAP_TONE },
  'screens/library/ManageFolders.svelte': { count: 1, why: ICON_DANGER },
  'screens/manage-keywords/FamilyRow.svelte': { count: 1, why: ICON_DANGER },
}

/** Check 2: `<button>` tags without `use:tooltip`. 237 of them in 59 files on
 *  2026-11-06 (the 73 that had a native `title` moved onto the tooltip the same day); piece (c)
 *  wrote the other 236 their hover text the same day, so the list is empty. An exception would
 *  go here with its reason; none is expected. */
export const BUTTONS_WITHOUT_HOVER_TEXT: Record<string, Allowed> = {}

/** Check 3: literal colours (hex, rgb(), hsl(), a named colour) in a component's styles.
 *  49 in 20 files on 2026-11-06, 36 in 18 after piece (b); piece (d) moved the rest onto tokens in
 *  app.css the same day (`--scrim`, `--paper`, and the fallbacks of tokens that
 *  already existed), so the list is empty. A component that needs a colour the tokens lack adds a
 *  token, in both themes. */
export const LITERAL_COLOURS: Record<string, Allowed> = {}

/** Check 4: elements that carry `aria-modal`, a modal dialog a component draws for itself. 20 on
 *  2026-11-06, each with its own backdrop (four looks of it) and its own Esc; piece (d) moved them
 *  all onto the frame the same day. */
export const MODAL_FRAMES: Record<string, Allowed> = {
  'shell/Dialog.svelte': {
    count: 1,
    why: 'the one dialog frame: every dialog renders it, so its backdrop, Esc and focus rules are written once',
  },
}

const CARD = 'a card or a tile, known by what it holds: 3:1 around each of them would shout'
const ROW = 'a row of a list: the line marks the one shown or pointed at, beside its fill'
const DIVIDER = 'the line between two parts of one control, whose own outline is 3:1'

/** Check 7: a button or a field drawn with the hairline (`--border`, 1.1 to 1.5 against the page)
 *  and not `--control-border` or `--field-border` (3:1, WCAG 2.2 SC 1.4.11). 63 rules on 2026-12-24,
 *  moved the same day; what is left is what its content already tells apart. */
export const HAIRLINE_CONTROLS: Record<string, Allowed> = {
  'screens/chat/ChatHistory.svelte': { count: 1, why: ROW },
  'screens/chat/RecordsCard.svelte': { count: 1, why: ROW },
  'screens/document-page/FirstPage.svelte': { count: 1, why: 'a picture of the first page, on white paper' },
  'screens/document-page/SourceViewer.svelte': { count: 1, why: DIVIDER },
  'screens/graph/ConceptIndex.svelte': { count: 1, why: ROW },
  'screens/library/DocumentGrid.svelte': { count: 1, why: CARD },
  'screens/library/HeaderBar.svelte': { count: 1, why: DIVIDER },
  'screens/library/HealthWords.svelte': { count: 1, why: ROW },
  'screens/library/Summary.svelte': { count: 5, why: CARD },
  'screens/manage-keywords/FamilyRow.svelte': { count: 1, why: DIVIDER },
  'screens/settings/Settings.svelte': { count: 1, why: 'the line between two search results' },
  'screens/taxonomy/FieldForest.svelte': { count: 1, why: CARD },
  'shell/GlobalSearch.svelte': { count: 1, why: ROW },
  'shell/Sidebar.svelte': { count: 1, why: ROW },
}

/** Check 8: a font size written as a number and not taken from the scale in app.css (`--text-xs` to
 *  `--text-display`). 332 of them, in 25 sizes, moved on 2026-12-24. */
export const TEXT_SIZES: Record<string, Allowed> = {
  'shell/Topbar.svelte': { count: 1, why: "the wordmark: a drawing of the app's name (ADR-012), not text" },
  'screens/document-page/DocumentHeader.svelte': {
    count: 1,
    why: "a document's own title, between a dialog's title and the first screen's",
  },
  'screens/document-page/EditSpacing.svelte': {
    count: 1,
    why: 'letters read one at a time, with a gap to press between each two',
  },
  'screens/chat/Markdown.svelte': { count: 2, why: 'em: code and a note inside an answer follow the text around them' },
  'screens/chat/Passage.svelte': { count: 1, why: 'em: code inside a passage follows the text around it' },
  'screens/settings/ProviderForm.svelte': { count: 1, why: 'em: code inside a sentence follows the text around it' },
}

/** Check 5: rules a component writes that another component also writes, word for word (each copy
 *  past the first). One number, not a list: a new copy fails the check, so the second component to
 *  need a rule moves it to shared.css. 211 on 2026-11-06; 179 after piece (d) the same day, which
 *  moved the dialog frame's copies (backdrop, frame, title, head, buttons) and the plainest `.muted`;
 *  178 on 2026-11-20 (A7b), when both turns' `.scopechip` moved into `ScopeChip.svelte`; 118 on
 *  2026-12-19, when the Settings pages were built from shared rows (`.set-*`);
 *  117 on 2026-12-20, when the composer's turning ring moved; 116 on 2026-12-21 (colour, item 8);
 *  114 on 2026-12-21, when small buttons reached 24 px (item 10); 111 on 2026-12-23, when
 *  *Provider & model* was built again on the shared styles; 104 on 2026-12-24, when the text
 *  sizes met on one scale and the references got one layout; 103 on 2026-12-25, when the
 *  definition card's links took the card's own size. */
export const COPIED_RULES: Allowed = {
  count: 103,
  why: 'ratchet, 2026-11-06: the copies left after ROADMAP 110 (d); a change that touches a copy moves it to shared.css',
}
