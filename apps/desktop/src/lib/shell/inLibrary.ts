// What *In your library?* says about a check: the search window's row, in plain words.
//
// The outcome is a rule's, not a reading (`read_surface/in_library.py`), so *little* says that it
// cannot tell, and *not found* names the word that settled it.

import type { InLibrary } from '../core/types/inLibrary'

function count(n: number, one: string): string {
  return `${n.toLocaleString('en-US')} ${one}${n === 1 ? '' : 's'}`
}

/** `“YOLO”`, `“bees” and “honey”`, `“a”, “b” and “c”`. */
function quoted(words: string[]): string {
  const marked = words.map((w) => `“${w}”`)
  const last = marked.pop() ?? ''
  return marked.length > 0 ? `${marked.join(', ')} and ${last}` : last
}

function nowhere(words: string[]): string {
  if (words.length === 0) return ''
  return ` No document holds ${words.length === 1 ? 'the word' : 'the words'} ${quoted(words)} on ${words.length === 1 ? 'its' : 'their'} own.`
}

/** The verdict in a word or two, then what it rests on. */
export function checkLine(check: InLibrary): { verdict: string; detail: string } {
  const near = check.documents.length > 0 ? ' These come nearest:' : ''
  switch (check.outcome) {
    case 'empty':
      return { verdict: 'Not yet.', detail: 'Your library holds no documents.' }
    case 'found': {
      const passages = check.documents.reduce((n, d) => n + d.passages.length, 0)
      const where = count(check.documents.length, 'document')
      return { verdict: 'Yes.', detail: `${count(passages, 'passage')} in ${where}:` }
    }
    case 'little':
      return {
        verdict: 'Not sure.',
        detail: `Your library may say it in other words.${nowhere(check.missing_words)}${near}`,
      }
    case 'not_found':
      return {
        verdict: 'It does not seem so.',
        detail: `${nowhere(check.missing_words)}${near}`.trim(),
      }
  }
}

/** A passage's own line: its page, when it has one, then its first words. */
export function passageLine(p: { page: number | null; excerpt: string }): string {
  return p.page === null ? p.excerpt : `p. ${p.page} · ${p.excerpt}`
}
