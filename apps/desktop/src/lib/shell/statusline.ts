// What the status bar says once the library is open (interface review item 15): is my library
// loaded, and does my text leave this computer. Pure, so it is tested under node:test.

import type { Health } from '../core/types/health.ts'

export type StatusFacts = Pick<
  Health,
  'document_count' | 'chunk_count' | 'model' | 'text_reach' | 'text_host' | 'text_sentence'
>

export interface StatusLine {
  text: string
  /** On hover: the model's full name and the sentence Provider & model shows. */
  detail: string
}

/** The bar's line. `answers` is false when no model can answer yet (a key is missing): a model
 *  named then would read as ready. An engine that stopped is said beside the line, not here. */
export function readyLine(h: StatusFacts, answers: boolean): StatusLine {
  const library = libraryPart(h)
  if (!answers) {
    return { text: join(library, 'no model to answer yet'), detail: 'Choose one in Settings, under Provider & model.' }
  }
  const model = modelName(h.model)
  const where =
    h.text_reach === 'this_computer' ? `${model} on this computer` : `${model} · ${leavesPart(h)}`
  return { text: join(library, where), detail: `Answers come from ${h.model}. ${h.text_sentence}` }
}

function libraryPart(h: StatusFacts): string {
  const n = h.document_count
  if (n == null) return '' // not counted, or an engine from before the count was served
  if (n === 0) return 'No documents yet'
  const documents = `${n.toLocaleString('en-US')} document${n === 1 ? '' : 's'}`
  return h.chunk_count === 0 ? `${documents}, not searchable yet` : documents
}

function leavesPart(h: StatusFacts): string {
  if (!h.text_host) return 'your text leaves this computer'
  const network = h.text_reach === 'local_network' ? ', on your network' : ''
  return `your text goes to ${h.text_host}${network}`
}

/** `ollama/llama3.1:8b` as `llama3.1`. The provider is dropped, and Ollama's size tag with it; a
 *  server's own name keeps what follows (`openrouter/meta/llama:free` is `meta/llama:free`). */
export function modelName(full: string): string {
  const cut = full.indexOf('/')
  const name = cut === -1 ? full : full.slice(cut + 1)
  return full.startsWith('ollama/') ? name.replace(/:[^:/]*$/, '') : name
}

function join(...parts: string[]): string {
  return parts.filter((p) => p !== '').join(' · ')
}
