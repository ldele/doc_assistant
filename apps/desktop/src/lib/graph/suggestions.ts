// What the *Suggested concepts* list says, pure: its groups and the one line under each name
// (ADR-080). The order inside a group is the server's.

import type { ConceptSuggestion } from '../core/types'

export interface SuggestionGroup {
  id: 'several' | 'words' | 'one'
  title: string
  items: ConceptSuggestion[]
}

/** Phrases several papers use, then single words, then what only one paper has. Empty groups go. */
export function suggestionGroups(waiting: ConceptSuggestion[]): SuggestionGroup[] {
  const several: ConceptSuggestion[] = []
  const words: ConceptSuggestion[] = []
  const one: ConceptSuggestion[] = []
  for (const s of waiting) {
    if (s.document_ids.length < 2) one.push(s)
    else if (s.key.includes(' ') || s.short_forms.length > 0) several.push(s)
    else words.push(s)
  }
  const groups: SuggestionGroup[] = [
    { id: 'several', title: 'Used in several papers', items: several },
    { id: 'words', title: 'Single words', items: words },
    { id: 'one', title: 'From one paper', items: one },
  ]
  return groups.filter((g) => g.items.length > 0)
}

const count = (n: number, one: string, many: string): string =>
  `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`

/** Said when the list is older than the library; `''` when it has seen every document. */
export function unseenBySuggestions(added: number | undefined): string {
  if (!added) return ''
  return `${count(added, 'document', 'documents')} added since this list was made. Look again to include ${added === 1 ? 'it' : 'them'}.`
}

/** Why it is offered, in one line: "In 7 documents and 35 titles · short form QA". */
export function suggestionReason(s: ConceptSuggestion): string {
  const parts = [`In ${count(s.document_ids.length, 'document', 'documents')}`]
  if (s.sources.includes('named_by_paper')) parts[0] = 'The name a paper gives its own work'
  else if (s.titles > 0) parts[0] += ` and ${count(s.titles, 'title', 'titles')}`
  if (s.short_forms.length > 0) parts.push(`short form ${s.short_forms.slice(0, 2).join(', ')}`)
  if (s.term_id !== null) parts.push('already one of your terms')
  return parts.join(' · ')
}
