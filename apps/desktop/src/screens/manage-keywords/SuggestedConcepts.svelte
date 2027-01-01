<script lang="ts">
  // *Suggested concepts* in Manage keywords (ADR-080): what the library's papers name, offered one
  // by one. Taking one on writes the vocabulary, so it happens here and not on the Graph tab
  // (ADR-017 A1). Nothing is looked for until the person asks; the run is on this computer, with
  // no model. It loads and answers by itself: App only hears that the concepts changed.
  import type { AnsweredSuggestion, ConceptSuggestionList, SuggestionAnswer } from '../../lib/core/types'
  import {
    answerSuggestion,
    buildConceptSuggestions,
    getConceptSuggestions,
    getSuggestionRun,
  } from '../../lib/core/api'
  import { suggestionGroups, suggestionReason, unseenBySuggestions } from '../../lib/graph/suggestions'
  import { plain } from '../../lib/graph/mentions'
  import { library } from '../../lib/library/documents.svelte'
  import Icon from '../../shell/Icon.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    hasConcepts,
    onAnswered,
  }: {
    hasConcepts: boolean
    onAnswered: () => void
  } = $props()

  const PAGE = 20
  let list = $state<ConceptSuggestionList | null>(null)
  // Open while there is no concept yet; decided once, so taking the first one on does not close it.
  let open = $state(false)
  let decided = false
  let running = $state(false)
  let error = $state<string | null>(null)
  let busy = $state<string | null>(null)
  let openKey = $state<string | null>(null)
  let last = $state<AnsweredSuggestion | null>(null)
  let foundNone = $state(false) // a run ended and the list is still empty
  let shown = $state<Record<string, number>>({})

  const groups = $derived(suggestionGroups(list?.waiting ?? []))
  const titles = $derived(new Map(library.list.map((d) => [d.id, d.title || d.filename])))
  const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

  async function load(): Promise<void> {
    try {
      list = await getConceptSuggestions()
      if (!decided) open = !hasConcepts
      decided = true
      error = null
    } catch (e) {
      error = message(e)
    }
  }

  let gone = false
  async function follow(): Promise<void> {
    running = true
    while (!gone) {
      const run = await getSuggestionRun()
      if (run.state !== 'running') {
        if (run.state === 'error') error = run.message ?? 'The search for concepts failed.'
        break
      }
      await new Promise((done) => setTimeout(done, 700))
    }
    running = false
    if (gone || error !== null) return
    await load()
    foundNone = list?.built_at === null
  }

  async function look(): Promise<void> {
    last = null
    error = null
    try {
      await buildConceptSuggestions()
      await follow()
    } catch (e) {
      running = false
      error = message(e)
    }
  }

  $effect(() => {
    void load()
    // A run started before the view was closed is still going: take it up again.
    void getSuggestionRun()
      .then((run) => (run.state === 'running' ? follow() : undefined))
      .catch(() => undefined)
    return () => {
      gone = true
    }
  })

  async function answer(key: string, label: string, value: SuggestionAnswer | null): Promise<void> {
    if (busy !== null) return
    busy = key
    try {
      await answerSuggestion(key, value)
      last = value === null ? null : { key, label, answer: value }
      await load()
      onAnswered()
    } catch (e) {
      error = message(e)
    } finally {
      busy = null
    }
  }
</script>

<section class="block" id="mk-suggested">
  <details bind:open>
    <summary>
      <h3>Suggested concepts{list && list.waiting.length > 0 ? ` (${list.waiting.length})` : ''}</h3>
    </summary>
    <p class="hint">
      Names your papers use for what they are about, taken from their text and from the titles they
      cite. Take on the ones you want on the graph. A plural or a short form does not need its own.
    </p>

    {#if error}
      <p class="small-err" role="alert">{error}</p>
    {/if}

    {#if running}
      <p class="hint" role="status">Looking through your documents…</p>
    {:else if list && list.built_at === null}
      <button class="btn btn-primary" onclick={look} type="button" disabled={library.loaded && library.list.length === 0} use:tooltip={'Read your documents for concepts. On this computer, without a model.'}>
        Look for concepts
      </button>
      {#if foundNone}<p class="hint" role="status">Nothing found to suggest. A concept needs a name two papers share, or one a paper spells out with its short form.</p>{/if}
      {#if library.loaded && library.list.length === 0}<p class="hint">Add documents in the Library first.</p>{/if}
    {:else if list}
      <div class="bar">
        <span class="hint" role="status">
          {#if last}
            {last.answer === 'taken' ? `“${last.label}” is a concept now.` : `“${last.label}” will not be offered again.`}
            <button class="linkish" type="button" disabled={busy !== null} onclick={() => last && answer(last.key, last.label, null)} use:tooltip={'Take this answer back'}>Undo</button>
          {:else}{unseenBySuggestions(list.n_documents_added)}{/if}
        </span>
        <button class="btn btn-quiet" onclick={look} type="button" use:tooltip={'Look through your documents again. Your answers are kept.'}>
          <Icon name="rotate-ccw" size={13} /> Look again
        </button>
      </div>

      {#each groups as g (g.id)}
        {@const limit = shown[g.id] ?? (g.id === 'several' ? PAGE : 5)}
        <h4>{g.title} ({g.items.length})</h4>
        <ul class="plain-list">
          {#each g.items.slice(0, limit) as s (s.key)}
            <li>
              <div class="row">
                <button
                  class="name"
                  type="button"
                  aria-expanded={openKey === s.key}
                  onclick={() => (openKey = openKey === s.key ? null : s.key)}
                  use:tooltip={openKey === s.key ? 'Hide the sentences' : 'Show sentences that use it'}
                >
                  <strong>{s.label}</strong>
                  <span class="why">{suggestionReason(s)}</span>
                </button>
                <button class="btn" type="button" disabled={busy !== null} onclick={() => answer(s.key, s.label, 'taken')} use:tooltip={`Make “${s.label}” a concept`}>Take on</button>
                <button class="btn btn-quiet" type="button" disabled={busy !== null} onclick={() => answer(s.key, s.label, 'not_concept')} use:tooltip={`Do not offer “${s.label}” again`}>Not a concept</button>
              </div>
              {#if openKey === s.key}
                <div class="evidence">
                  {#each s.evidence as e (e.chunk_key)}
                    <p>“{plain(e.sentence)}” <span class="from">{titles.get(e.document_id) ?? ''}</span></p>
                  {/each}
                </div>
              {/if}
            </li>
          {/each}
        </ul>
        {#if g.items.length > limit}
          <button class="linkish" type="button" onclick={() => (shown = { ...shown, [g.id]: limit + PAGE })} use:tooltip={'Show more of this group'}>
            Show {Math.min(PAGE, g.items.length - limit)} more
          </button>
        {/if}
      {:else}
        <p class="hint">Nothing left to answer. New documents may bring more: look again after adding some.</p>
      {/each}

      {#if list.answered.length > 0}
        <details class="answered">
          <summary>Your answers ({list.answered.length})</summary>
          <ul class="plain-list">
            {#each list.answered as a (a.key)}
              <li class="row">
                <span class="name">{a.label} <span class="why">{a.answer === 'taken' ? 'concept' : 'not a concept'}</span></span>
                <button class="linkish" type="button" disabled={busy !== null} onclick={() => answer(a.key, a.label, null)} use:tooltip={`Take the answer about “${a.label}” back`}>Undo</button>
              </li>
            {/each}
          </ul>
        </details>
      {/if}
    {/if}
  </details>
</section>

<style>
  summary {
    cursor: pointer;
  }
  h3 {
    display: inline;
    font-size: var(--text-meta);
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--fg-2);
  }
  h4 {
    margin: var(--space-3) 0 var(--space-1);
    font-size: var(--text-sm);
  }
  .hint {
    margin: 0.3rem 0 0.5rem;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .bar,
  .row {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .bar .hint,
  .name {
    flex: 1;
    min-width: 0;
  }
  li {
    border-top: 1px solid var(--border);
    padding: 0.3rem 0;
  }
  button.name {
    border: none;
    background: none;
    color: var(--fg);
    font: inherit;
    text-align: left;
    cursor: pointer;
    padding: 0.15rem 0;
    min-height: 24px;
  }
  .why,
  .from {
    color: var(--fg-2);
    font-size: var(--text-meta);
  }
  .why {
    margin-left: 0.4rem;
  }
  .evidence {
    padding: 0 0 0.3rem var(--space-3);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .evidence p {
    margin: 0.3rem 0;
  }
  .from {
    display: block;
  }
  .answered {
    margin-top: var(--space-3);
    font-size: var(--text-sm);
  }
  @media (max-width: 560px) {
    .row {
      flex-wrap: wrap;
    }
    button.name {
      flex-basis: 100%;
    }
  }
</style>
