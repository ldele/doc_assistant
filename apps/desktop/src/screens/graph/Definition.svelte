<script lang="ts">
  // A concept's definition, chosen from candidates that keep their source (ADR-053, ROADMAP 93).
  // Lives in the Graph tab's concept panel — the user's choice, 2026-09-21: a definition is read
  // where the concept is, so it is written there too.
  //
  // Nothing on this card overwrites anything. A passage from the library, the user's own words
  // and (93b) a model's text sit side by side; "Use this" picks one and the previous one goes back
  // to the suggestions; "Undo" walks back one step. Each passage shows where it came from and why
  // it is graded the way it is — the reasons are the evidence, never a verdict.
  //
  // Self-contained like GapList: it fetches its own data and owns its writes, and every write
  // answers with the refreshed candidates, so the card never patches its own copy.
  // `onOpenPassage` is the one host hook — it opens a passage where it was written.
  //
  // Below the options, "How your library uses it" — ADR-053's second layer: a plain sentence from
  // each of the documents that use the word most. Read-only; nothing there can be chosen. It is
  // the context a found definition usually lacks (the user's labels, 2026-09-22).
  //
  // Last, what the text says about the name itself (ROADMAP 93, ADR-053 decision 4): a short or
  // long form the library gives beside one of its forms, a name mostly cited as an author, and —
  // for a label no sentence uses — where it does occur. Only what the user's answers supported
  // (tests/eval/baselines/term_signals_2026-10-14.md); offered, never applied — a form is added in
  // Manage keywords. The server marks each example; the card only renders the marks.
  import { untrack } from 'svelte'
  import type { ConceptDefinitions, ConceptSignals, ConceptUsage, DefinitionCandidate, SignalExample } from '../../lib/core/types'
  import {
    addDefinition,
    chooseDefinition,
    dismissDefinition,
    extractDefinitions,
    getDefinitions,
    getSignals,
    getUsage,
    restoreDefinition,
    undoDefinition,
  } from '../../lib/core/api'
  import ConfirmDialog from '../../shell/ConfirmDialog.svelte'
  import Icon from '../../shell/Icon.svelte'
  import { displayText, gradeLabel, groupCandidates, sourceLabel, usageSource } from '../../lib/graph/definitions'
  import { emphasisMarks, withoutEmphasis } from '../../lib/graph/emphasis'
  import {
    citedLine,
    exampleSource,
    hasNewOffer,
    hasSignals,
    markedSegments,
    offerLine,
    offerMeta,
    placeHint,
    placeLabel,
    placeMeta,
    readScope,
    silentLine,
  } from '../../lib/graph/signals'
  import { shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    conceptId,
    onOpenPassage,
  }: {
    conceptId: string
    onOpenPassage: (chunkKey: string) => void
  } = $props()

  let view = $state<ConceptDefinitions | null>(null)
  let loading = $state(true)
  let busy = $state(false)
  let looking = $state(false)
  // A quote as plain text: whitespace collapsed and the extractor's emphasis markers dropped
  // (`_**Fox, 2018**_`). Display only — the passage stays verbatim (ADR-043).
  const readable = (text: string): string => displayText(withoutEmphasis(text))
  let looked = $state(false)
  let error = $state<string | null>(null)
  let writing = $state(false)
  let draft = $state('')
  let showDismissed = $state(false)
  /** The chosen definition waiting on the user's confirm to be dismissed, or null. */
  let confirmDismiss = $state<string | null>(null)
  let openReasons = $state<string | null>(null)
  let usage = $state<ConceptUsage | null>(null)
  let usageError = $state<string | null>(null)
  let signals = $state<ConceptSignals | null>(null)
  let signalsError = $state<string | null>(null)

  const groups = $derived(groupCandidates(view))
  // ADR-054: a *term* is a row nobody has taken on. Its card shows what the library says and
  // offers no write — a definition is chosen for a concept, and the server answers 409 otherwise.
  const isConcept = $derived(view?.is_concept !== false)

  // Reload whenever the selected concept changes; a stale answer for the previous concept is
  // dropped rather than painted over the new one.
  $effect(() => {
    void conceptId
    writing = false
    draft = ''
    showDismissed = false
    looked = false
    untrack(load)
  })
  // The Graph tab can open on last session's copy, before the engine answers: the card then waits,
  // and loads when it does. Only what is still owed is asked again, so an engine that comes back
  // while a definition is being written does not clear the draft.
  let owed = false
  $effect(() => {
    if (shell.status === 'ready' && owed) untrack(load)
  })

  function load(): void {
    const id = conceptId
    loading = true
    error = null
    owed = shell.status !== 'ready'
    if (owed) return
    getDefinitions(id)
      .then((v) => {
        if (id === conceptId) view = v
      })
      .catch((e) => {
        if (id !== conceptId) return
        error = e instanceof Error ? e.message : String(e)
        owed = true
      })
      .finally(() => {
        if (id === conceptId) loading = false
      })
    usage = null
    usageError = null
    getUsage(id)
      .then((u) => {
        if (id === conceptId) usage = u
      })
      .catch((e) => {
        if (id === conceptId) usageError = e instanceof Error ? e.message : String(e)
      })
    signals = null
    signalsError = null
    getSignals(id)
      .then((s) => {
        if (id === conceptId) signals = s
      })
      .catch((e) => {
        if (id === conceptId) signalsError = e instanceof Error ? e.message : String(e)
      })
  }

  async function run(op: () => Promise<ConceptDefinitions>): Promise<void> {
    if (busy) return
    busy = true
    error = null
    try {
      view = await op()
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    } finally {
      busy = false
    }
  }

  async function look(): Promise<void> {
    looking = true
    await run(() => extractDefinitions(conceptId))
    looking = false
    // A look that finds nothing leaves the card as it was; say that it looked, or the button
    // reads as if it had done nothing.
    looked = true
  }

  async function save(): Promise<void> {
    const text = draft.trim()
    if (!text) return
    await run(() => addDefinition(conceptId, text))
    if (!error) {
      writing = false
      draft = ''
    }
  }

  function startWriting(from: DefinitionCandidate | null = null): void {
    draft = from ? readable(from.text) : ''
    writing = true
  }
</script>

<section class="defcard" aria-label="Definition">
  <div class="defhead">
    <h3>Definition</h3>
    <div class="defactions">
      {#if isConcept && view?.can_undo}
        <button class="btn" onclick={() => run(() => undoDefinition(conceptId))} disabled={busy} type="button" use:tooltip={'Take back the last change'}>
          <Icon name="rotate-ccw" size={13} /> Undo
        </button>
      {/if}
      {#if isConcept && !writing}
        <button class="btn" onclick={() => startWriting()} disabled={busy} type="button" use:tooltip={'Write a definition in your own words'}>
          <Icon name="pencil" size={13} /> Write your own
        </button>
      {/if}
    </div>
  </div>

  {#if loading}
    <p class="muted">Loading…</p>
  {:else}
    {#if error}
      <p class="small-err">{error}</p>
    {/if}

    {#if groups.chosen}
      {@const c = groups.chosen}
      <blockquote class="chosen">
        <p>{readable(c.text)}</p>
        <footer>
          <span class="src">{sourceLabel(c)}</span>
          {#if c.chunk_key}
            <button class="linkish" onclick={() => c.chunk_key && onOpenPassage(c.chunk_key)} type="button" use:tooltip={'Open the passage this definition comes from'}>Open passage →</button>
          {/if}
          {#if isConcept}
            <!-- Danger (ADR-063 choices 1 and 4): it takes away the definition you chose, so it
                 is red, names the act, and confirms, though Undo would bring it back. -->
            <button
              class="btn btn-danger"
              onclick={() => (confirmDismiss = c.id)}
              disabled={busy}
              type="button"
              use:tooltip={'Take this definition off the concept, after you confirm; Undo brings it back'}
            >
              Dismiss…
            </button>
          {/if}
        </footer>
      </blockquote>
    {:else if isConcept}
      <p class="muted none">No definition chosen yet.</p>
    {:else}
      <p class="muted none">A term has no definition to choose. What the library says is below.</p>
    {/if}

    {#if isConcept && writing}
      <div class="writer">
        <textarea bind:value={draft} rows="3" placeholder="What does this concept mean, in your library?" aria-label="Your definition"></textarea>
        <div class="writeractions">
          <button class="btn btn-primary" onclick={save} disabled={busy || !draft.trim()} type="button" use:tooltip={!draft.trim() ? 'Write something first' : 'Keep your definition and make it the chosen one'}>Save and use</button>
          <button class="btn" onclick={() => (writing = false)} type="button" use:tooltip={'Stop writing; nothing is saved'}>Cancel</button>
          <span class="muted hint">Saving keeps every other option; nothing is replaced.</span>
        </div>
      </div>
    {/if}

    {#if groups.suggested.length > 0}
      <h4>
        {#if !isConcept}Sentences that define it{:else if groups.chosen}Other options{:else}Options{/if}
        ({groups.suggested.length})
      </h4>
      <ul class="cands">
        {#each groups.suggested as c (c.id)}
          <li class="cand">
            <p class="ctext">{readable(c.text)}</p>
            <div class="cmeta">
              <button
                class="grade {c.grade}"
                onclick={() => (openReasons = openReasons === c.id ? null : c.id)}
                aria-expanded={openReasons === c.id}
                type="button"
                use:tooltip={'Show or hide why this wording got this grade'}
              >
                {gradeLabel(c.grade)}
              </button>
              <span class="src">{sourceLabel(c)}</span>
              {#if c.chunk_key}
                <button class="linkish" onclick={() => c.chunk_key && onOpenPassage(c.chunk_key)} type="button" use:tooltip={'Open the passage this wording comes from'}>Open passage →</button>
              {/if}
            </div>
            {#if openReasons === c.id && c.reasons.length > 0}
              <ul class="reasons">
                {#each c.reasons as r (r)}<li>{r}</li>{/each}
              </ul>
            {/if}
            {#if isConcept}
              <div class="cactions">
                <button class="btn" onclick={() => run(() => chooseDefinition(conceptId, c.id))} disabled={busy} type="button" use:tooltip={'Make this wording the concept’s definition'}>
                  <Icon name="check" size={13} /> Use this
                </button>
                <button class="btn" onclick={() => startWriting(c)} disabled={busy} type="button" use:tooltip={'Start your own definition from this wording'}>
                  Edit into my own
                </button>
                <button class="linkish" onclick={() => run(() => dismissDefinition(conceptId, c.id))} disabled={busy} type="button" use:tooltip={'Hide this option; Show dismissed brings it back'}>Dismiss</button>
              </div>
            {/if}
          </li>
        {/each}
      </ul>
    {/if}

    {#if view && !view.extracted}
      <p class="look">
        <button class="btn" onclick={look} disabled={busy} type="button" use:tooltip={looking ? 'Reading your library…' : 'Search your library for sentences that define it'}>
          <Icon name="search" size={13} /> {looking ? 'Looking…' : 'Look in my library'}
        </button>
        <span class="muted">
          {#if isConcept}
            Finds sentences that define it, with where each one is. Takes a few seconds.
          {:else}
            Finds sentences that define it, with where each one is. Nothing is stored for a term.
          {/if}
        </span>
      </p>
      {#if looked && !looking && !error}
        <p class="muted thin">
          Looked: no sentence in your library reads as a definition of it.
        </p>
      {/if}
    {:else if view && view.thin && isConcept}
      <p class="muted thin">
        Your library has little to go on for this concept: no sentence in it reads as a definition.
        Writing your own is a good option here.
      </p>
    {/if}

    {#if usage && usage.examples.length > 0}
      <h4>How your library uses it</h4>
      <ul class="uses">
        {#each usage.examples as u (u.chunk_key + u.text)}
          <li>
            <p class="utext">{readable(u.text)}</p>
            <div class="cmeta">
              <span class="src">{usageSource(u)}</span>
              <button class="linkish" onclick={() => onOpenPassage(u.chunk_key)} type="button" use:tooltip={'Open the passage this example comes from'}>Open passage →</button>
            </div>
          </li>
        {/each}
      </ul>
    {:else if usage && !usage.available}
      <p class="muted small">The keyword index is not built yet, so how your library uses it can't be shown.</p>
    {:else if usageError}
      <p class="muted small">Couldn't load how your library uses it: {usageError}</p>
    {/if}

    {#if signals && hasSignals(signals)}
      {@const s = signals}
      {#if s.offers.length > 0}
        <h4>Short and long forms in your library</h4>
        <ul class="uses">
          {#each s.offers as o (o.kind + o.form + o.beside)}
            <li>
              <p class="sline">{offerLine(o)} <span class="muted">· {offerMeta(o)}</span></p>
              {@render quote(o.example, false)}
            </li>
          {/each}
        </ul>
        {#if hasNewOffer(s)}
          <p class="muted small">Offered, not added. To add one as a form, use Manage keywords.</p>
        {/if}
      {/if}
      {#if s.cited}
        <h4>Cited as an author</h4>
        <ul class="uses">
          <li>
            <p class="sline">{citedLine(s.cited)}</p>
            {#if s.cited.example}{@render quote(s.cited.example, false)}{/if}
          </li>
        </ul>
      {/if}
      {#if s.silent}
        <h4>Not in your library's sentences</h4>
        <p class="muted small">{silentLine(s)}</p>
        {#if s.places.length > 0}
          <ul class="uses">
            {#each s.places as p (p.place)}
              <li>
                <p class="sline">
                  {placeLabel(p.place)} <span class="muted">· {placeMeta(p)}</span>
                </p>
                {#if placeHint(p.place)}<p class="muted hintline">{placeHint(p.place)}</p>{/if}
                {@render quote(p.example, true)}
              </li>
            {/each}
          </ul>
        {/if}
      {/if}
      {#if readScope(s)}
        <p class="muted small">{readScope(s)}</p>
      {/if}
    {:else if signalsError}
      <p class="muted small">Couldn't read what the text says about it: {signalsError}</p>
    {/if}

    {#if groups.dismissed.length > 0}
      <button class="linkish small" onclick={() => (showDismissed = !showDismissed)} aria-expanded={showDismissed} type="button" use:tooltip={showDismissed ? 'Hide the options you dismissed' : 'List the options you dismissed, to restore one'}>
        {showDismissed ? 'Hide' : 'Show'} dismissed ({groups.dismissed.length})
      </button>
      {#if showDismissed}
        <ul class="cands dismissed">
          {#each groups.dismissed as c (c.id)}
            <li class="cand">
              <p class="ctext">{readable(c.text)}</p>
              <div class="cactions">
                <span class="src">{sourceLabel(c)}</span>
                <button class="linkish" onclick={() => run(() => restoreDefinition(conceptId, c.id))} disabled={busy} type="button" use:tooltip={'Put this option back among the others'}>Restore</button>
              </div>
            </li>
          {/each}
        </ul>
      {/if}
    {/if}
  {/if}
</section>

{#if confirmDismiss !== null}
  {@const id = confirmDismiss}
  <ConfirmDialog
    title="Dismiss the chosen definition?"
    body="It moves to the dismissed list below, and this concept has no chosen definition until you choose one. Undo, or Restore in that list, brings it back."
    confirmLabel="Dismiss"
    confirmIcon={null}
    {busy}
    onConfirm={async () => {
      await run(() => dismissDefinition(conceptId, id))
      confirmDismiss = null
    }}
    onClose={() => (confirmDismiss = null)}
  />
{/if}

{#snippet quote(e: SignalExample, cut: boolean)}
  <p class="utext">
    {#if cut}<span class="muted">…</span>{/if}{#each markedSegments(e, emphasisMarks(e.text)) as seg, i (i)}{#if seg.mark}<mark>{seg.text}</mark>{:else}{seg.text}{/if}{/each}{#if cut}<span class="muted">…</span>{/if}
  </p>
  <div class="cmeta">
    <span class="src">{exampleSource(e)}</span>
    <button class="linkish" onclick={() => onOpenPassage(e.chunk_key)} type="button" use:tooltip={'Open the passage this comes from'}>Open passage →</button>
  </div>
{/snippet}

<style>
  .defcard {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: var(--space-3);
    background: var(--surface);
  }
  .defhead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
    flex-wrap: wrap;
  }
  h3 {
    margin: 0;
    font-size: var(--text-sm);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--fg-2);
  }
  h4 {
    margin: var(--space-2) 0 0;
    font-size: var(--text-sm);
    color: var(--fg-2);
    font-weight: 600;
  }
  .defactions,
  .cactions,
  .writeractions,
  .cmeta {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    flex-wrap: wrap;
  }
  .muted {
    color: var(--fg-2);
  }
  .none,
  .thin {
    margin: 0;
    font-size: var(--text-sm);
  }
  .chosen {
    margin: 0;
    border-left: 3px solid var(--accent);
    padding: var(--space-1) var(--space-3);
  }
  .chosen p {
    margin: 0 0 var(--space-1);
    line-height: 1.5;
  }
  .chosen footer {
    display: flex;
    gap: var(--space-3);
    align-items: center;
    flex-wrap: wrap;
    font-size: var(--text-sm);
  }
  .src {
    font-size: var(--text-sm);
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .cands {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .cand {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: var(--space-2) var(--space-3);
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  .dismissed .cand {
    opacity: 0.75;
  }
  .uses {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  .uses li {
    border-left: 2px solid var(--border);
    padding-left: var(--space-3);
    display: flex;
    flex-direction: column;
    gap: var(--space-1);
  }
  .uses .cmeta {
    font-size: var(--text-sm);
  }
  .utext {
    margin: 0;
    line-height: 1.45;
    font-size: var(--text-sm);
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .small {
    margin: 0;
    font-size: var(--text-sm);
  }
  .sline {
    margin: 0;
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .hintline {
    margin: 0;
    font-size: var(--text-meta);
  }
  mark {
    background: var(--mark-bg);
    color: inherit;
    border-radius: 3px;
    padding: 0.05rem 0.1rem;
  }
  .ctext {
    margin: 0;
    line-height: 1.45;
    font-size: var(--text-sm);
  }
  .grade {
    font: inherit;
    font-size: var(--text-xs);
    border-radius: 999px;
    padding: 0 0.45rem;
    border: 1px solid var(--control-border);
    background: var(--surface-2);
    color: var(--fg);
    cursor: pointer;
  }
  .grade.strong {
    border-color: var(--accent);
    color: var(--accent);
  }
  .grade.thin {
    color: var(--fg-2);
  }
  .reasons {
    margin: 0;
    padding-left: 1.1rem;
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
  .writer {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
  }
  textarea {
    font: inherit;
    font-size: var(--text-sm);
    color: var(--fg);
    background: var(--surface-2);
    border: 1px solid var(--field-border);
    border-radius: 8px;
    padding: var(--space-2);
    resize: vertical;
    width: 100%;
    box-sizing: border-box;
  }
  .hint {
    font-size: var(--text-sm);
  }
  .look {
    margin: 0;
    display: flex;
    align-items: center;
    gap: var(--space-2);
    flex-wrap: wrap;
    font-size: var(--text-sm);
  }
  .linkish {
    border: none;
    background: none;
    color: var(--accent);
    cursor: pointer;
    font: inherit;
    /* The card's own size: what it stands beside is --text-sm, the page around it is not. */
    font-size: var(--text-sm);
    min-height: 24px;
    padding: 0;
  }
  .linkish.small {
    align-self: flex-start;
  }
  .linkish:disabled {
    opacity: 0.6;
    cursor: default;
  }
</style>
