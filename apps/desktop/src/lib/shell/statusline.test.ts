import { test } from 'node:test'
import assert from 'node:assert/strict'

import { modelName, readyLine, type StatusFacts } from './statusline.ts'

const here: StatusFacts = {
  document_count: 28,
  chunk_count: 6850,
  model: 'ollama/llama3.1:8b',
  text_reach: 'this_computer',
  text_host: 'localhost',
  text_sentence: 'Your questions and the passages found for them stay on this computer.',
}
const text = (over: Partial<StatusFacts>, answers = true) => readyLine({ ...here, ...over }, answers).text

test('a local model: the library, then the model on this computer', () => {
  assert.equal(text({}), '28 documents · llama3.1 on this computer')
  assert.equal(text({ document_count: 1 }), '1 document · llama3.1 on this computer')
  assert.equal(text({ document_count: 10234 }), '10,234 documents · llama3.1 on this computer')
})

test('text that leaves is said, with the host it goes to', () => {
  const claude = { model: 'anthropic/claude-haiku-5-5', text_reach: 'elsewhere', text_host: 'api.anthropic.com' } as const
  assert.equal(text(claude), '28 documents · claude-haiku-5-5 · your text goes to api.anthropic.com')
  // The name says Ollama and localhost answers; the text still goes elsewhere.
  assert.equal(
    text({ model: 'ollama/gemma4:cloud', text_reach: 'elsewhere', text_host: 'ollama.com' }),
    '28 documents · gemma4 · your text goes to ollama.com',
  )
  assert.equal(
    text({ text_reach: 'local_network', text_host: '192.168.1.20' }),
    '28 documents · llama3.1 · your text goes to 192.168.1.20, on your network',
  )
  assert.equal(text({ text_reach: 'elsewhere', text_host: '' }), '28 documents · llama3.1 · your text leaves this computer')
})

test('an empty, an unsearchable and an uncounted library each say what is known', () => {
  assert.equal(text({ document_count: 0, chunk_count: 0 }), 'No documents yet · llama3.1 on this computer')
  assert.equal(text({ chunk_count: 0 }), '28 documents, not searchable yet · llama3.1 on this computer')
  assert.equal(text({ document_count: null }), 'llama3.1 on this computer')
})

test('no model that can answer is said, never a model named as if it were ready', () => {
  assert.equal(text({ model: 'anthropic/claude-haiku-5-5' }, false), '28 documents · no model to answer yet')
})

test('the hover text keeps the full model name and the approved sentence', () => {
  assert.equal(readyLine(here, true).detail, `Answers come from ollama/llama3.1:8b. ${here.text_sentence}`)
})

test('model names: the provider goes, a size tag goes with Ollama only', () => {
  assert.equal(modelName('ollama/llama3.1:8b'), 'llama3.1')
  assert.equal(modelName('ollama/library/qwen3:14b'), 'library/qwen3')
  assert.equal(modelName('openrouter/meta/llama:free'), 'meta/llama:free')
  assert.equal(modelName('bare'), 'bare')
})
