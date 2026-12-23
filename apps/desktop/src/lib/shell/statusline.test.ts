import { test } from 'node:test'
import assert from 'node:assert/strict'

import { libraryLine, modelLine, modelName, type StatusFacts } from './statusline.ts'

const here: StatusFacts = {
  document_count: 28,
  chunk_count: 6850,
  model: 'ollama/llama3.1:8b',
  text_reach: 'this_computer',
  text_host: 'localhost',
}
const library = (over: Partial<StatusFacts>) => libraryLine({ ...here, ...over })
const model = (over: Partial<StatusFacts>) => modelLine({ ...here, ...over })

test('the library: how many documents, and what is known when there are none to search', () => {
  assert.equal(library({}), '28 documents')
  assert.equal(library({ document_count: 1 }), '1 document')
  assert.equal(library({ document_count: 10234 }), '10,234 documents')
  assert.equal(library({ document_count: 0, chunk_count: 0 }), 'No documents yet')
  assert.equal(library({ chunk_count: 0 }), '28 documents, not searchable yet')
  assert.equal(library({ document_count: null }), 'Library open')
})

test('the model: its name, and the host the text goes to when it leaves', () => {
  assert.equal(model({}), 'llama3.1 on this computer')
  const claude = { model: 'anthropic/claude-haiku-5-5', text_reach: 'elsewhere', text_host: 'api.anthropic.com' } as const
  assert.equal(model(claude), 'claude-haiku-5-5 · your text goes to api.anthropic.com')
  // The name says Ollama and localhost answers; the text still goes elsewhere.
  assert.equal(
    model({ model: 'ollama/gemma4:cloud', text_reach: 'elsewhere', text_host: 'ollama.com' }),
    'gemma4 · your text goes to ollama.com',
  )
  assert.equal(
    model({ text_reach: 'local_network', text_host: '192.168.1.20' }),
    'llama3.1 · your text goes to 192.168.1.20, on your network',
  )
  assert.equal(model({ text_reach: 'elsewhere', text_host: '' }), 'llama3.1 · your text leaves this computer')
})

test('model names: the provider goes, a size tag goes with Ollama only', () => {
  assert.equal(modelName('ollama/llama3.1:8b'), 'llama3.1')
  assert.equal(modelName('ollama/library/qwen3:14b'), 'library/qwen3')
  assert.equal(modelName('openrouter/meta/llama:free'), 'meta/llama:free')
  assert.equal(modelName('bare'), 'bare')
})
