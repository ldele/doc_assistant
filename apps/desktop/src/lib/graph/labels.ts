// How a concept's name is shown, on every screen that shows one (ADR-053 decision 3, ADR-054).
//
// The library's own spelling wins when it writes the word in a case — `dIN`, not the stored
// `din`; `Cre`, not `cre` — because the lower-cased label loses a difference the text keeps
// (`Din` is the join in "vitamin Din"). The label itself is never changed: every write and every
// match still uses `label`; this is display only. The server decides the spelling
// (`written_forms.shown_labels`); these two functions only apply it, so the graph, the vocabulary
// search, the gap list, the taxonomy view and Manage keywords cannot disagree.

import type { FormChange } from '../core/types'

export interface Labelled {
  label: string
  written?: string | null
}

export function shownLabel(node: Labelled): string {
  return node.written ?? node.label
}

/** The same rule for a payload that names its fields otherwise (`canonical`, `source_label`). */
export function shownName(label: string, written: string | null = null): string {
  return written ?? label
}

/** "7 more through the broad form `distillation`" — what sits beside a concept's documents
 *  (ADR-054). Empty when nothing does, so a caller renders nothing. The count is never added to
 *  the concept's own: a broad form also matches other things. */
export function broadSummary(broadDocuments: number, broadForms: readonly string[]): string {
  if (broadDocuments <= 0 || broadForms.length === 0) return ''
  const forms = broadForms.join(', ')
  const noun = broadForms.length === 1 ? 'the broad form' : 'the broad forms'
  return `${broadDocuments} more through ${noun} ${forms}`
}

/** What sits beside a concept's documents when reference lists name it too (ROADMAP 95). `apart`
 *  is how many of `documents` are not among the concept's own: their text never names it, so they
 *  are not counted there. Empty when no list names it. */
export function referenceSummary(documents: number, apart: number): string {
  if (documents <= 0) return ''
  if (documents === 1)
    return apart === 0
      ? 'Also named in the reference list of 1 document, which names it in its own text too.'
      : 'Also named in the reference list of 1 document. Its own text does not name it, so it is not counted above.'
  const n = (value: number) => value.toLocaleString('en-US')
  const lists = `Also named in the reference lists of ${n(documents)} documents`
  if (apart === 0) return `${lists}, which name it in their own text too.`
  const who = apart === documents ? 'None of them names' : `${n(apart)} of them never ${apart === 1 ? 'names' : 'name'}`
  return `${lists}. ${who} it in the text itself, so ${apart === 1 ? 'that one is' : 'those are'} not counted above.`
}

/** A concept whose name or forms changed since the graph was built, and how where the graph knows. */
export interface ChangedConcept {
  name: string
  changes: readonly FormChange[]
}

// How many concepts a notice names before it counts the rest: a banner listing twenty names is
// not read, and the count still says how far behind the graph is. The same for one concept's forms.
const NAMED_IN_NOTICE = 3

const CHANGE_TEXT: Record<FormChange['change'], (form: string) => string> = {
  renamed: (form) => `now named “${form}”`,
  added: (form) => `added “${form}”`,
  added_broad: (form) => `added “${form}” as broad`,
  removed: (form) => `removed “${form}”`,
  now_broad: (form) => `“${form}” is now broad`,
  now_exact: (form) => `“${form}” is now exact`,
}

function named({ name, changes }: ChangedConcept): string {
  if (changes.length === 0) return name
  const listed = changes.slice(0, NAMED_IN_NOTICE).map((c) => CHANGE_TEXT[c.change](c.form))
  const more = changes.length - listed.length
  return `${name} (${listed.join(', ')}${more > 0 ? ` and ${more} more` : ''})`
}

/** The graph's notice for concepts whose name or forms changed since it was built (ADR-054).
 *  Their counts are still the old forms' counts, and no node or edge says so. It says which form
 *  and what happened to it (KI-68): the concept alone does not say whether the rebuild matters.
 *  Empty when nothing changed, so a caller renders nothing.
 *
 *  `recorded` is false for a graph built before it kept that record: it cannot tell, and the
 *  notice says so instead of claiming a change — the rebuild it sits beside starts the record. */
export function formsChangedNotice(
  concepts: readonly ChangedConcept[],
  recorded: boolean = true,
): string {
  if (!recorded)
    return "This graph was built before it recorded each concept's name and forms, so it cannot tell whether they changed."
  if (concepts.length === 0) return ''
  const shown = concepts.slice(0, NAMED_IN_NOTICE)
  const listed = shown.map(named).join(shown.some((c) => c.changes.length > 0) ? '; ' : ', ')
  const more = concepts.length - shown.length
  const who = more > 0 ? `${listed} and ${more} more` : listed
  return `Name or forms changed since this graph was built: ${who}.`
}
