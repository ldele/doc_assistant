<script lang="ts">
  // Settings > Retrieval: how an answer is put together. Three boxes: the *Trial settings*, whose
  // changes last until the app restarts; the one saved default an answer has, whether its sources
  // may carry contested / superseded chips (ADR-027 D2); and the *Locked defaults* the sandbox
  // starts from, read-only. The overrides are App's (ADR-010: in memory only); this page writes
  // them through `bind:overrides`. The window holds the saved default's in-flight state.
  import type { RagOverrides, Settings } from '../../lib/core/types'
  import { setMarkersEnabled } from '../../lib/core/api'
  import { difference } from '../../lib/chat/trial'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    settings = $bindable(),
    overrides = $bindable(),
    markersBusy = $bindable(),
    markersError = $bindable(),
  }: {
    settings: Settings
    overrides: RagOverrides
    markersBusy: boolean
    markersError: string | null
  } = $props()

  // Effective (session-override-or-locked-default) values the sandbox controls display.
  const effTopK = $derived(overrides.top_k ?? settings.top_k)
  const effSynthesisMode = $derived(overrides.synthesis_mode ?? settings.synthesis_mode)
  const effMultiQuery = $derived(overrides.use_multi_query ?? settings.use_multi_query)
  const effMarkersEnabled = $derived(
    overrides.epistemics_markers_enabled ?? settings.epistemics_markers_enabled,
  )
  const effEvidence = $derived(overrides.reviewer_evidence_chars ?? settings.reviewer_evidence_chars)
  const changed = $derived(Object.values(overrides).some((v) => v !== null && v !== undefined))

  const mode = (m: 'ai' | 'human') => (m === settings.synthesis_mode ? null : m)

  function resetSandbox(): void {
    overrides = {}
  }

  // Commit on change (blur/Enter/spinner), not per keystroke: a partial value ("15" en route to
  // 1500, or a cleared field) must never become the override, since the API rejects out-of-range
  // with a 422 and every later question would fail on it. Out-of-range clamps to the API bounds
  // [200, 6000]; an emptied field drops the override entirely (back to the locked default).
  function setEvidence(el: HTMLInputElement): void {
    if (el.value.trim() === '') {
      overrides.reviewer_evidence_chars = null
      el.value = String(effEvidence)
      return
    }
    const n = Math.round(Number(el.value))
    const clamped = Number.isFinite(n) ? Math.min(6000, Math.max(200, n)) : effEvidence
    overrides.reviewer_evidence_chars = difference(clamped, settings.reviewer_evidence_chars)
    el.value = String(clamped)
  }

  // The persisted answer-layer default, distinct from the sandbox's: it survives a restart and
  // becomes the sandbox's baseline. On failure the switch snaps back to the server state.
  async function applyMarkersDefault(el: HTMLInputElement): Promise<void> {
    if (markersBusy) return
    markersBusy = true
    markersError = null
    try {
      settings = await setMarkersEnabled(el.checked)
    } catch (e) {
      markersError = String(e)
    } finally {
      el.checked = settings.epistemics_markers_enabled
      markersBusy = false
    }
  }

  const REINGEST = 'Needs a re-ingest to change.'
  const locked = $derived<{ name: string; value: string; note: string }[]>([
    { name: 'LLM', value: `${settings.provider} / ${settings.model}`, note: 'Chosen in Provider & model.' },
    { name: 'Search model', value: settings.embedding_model, note: '' },
    {
      name: 'Candidate pool',
      value: String(settings.candidate_k),
      note: 'Passages found before reranking; Top-K cuts it after.',
    },
    {
      name: 'Retrieval weights',
      value: `bm25 ${settings.retrieval_weights.bm25} / vector ${settings.retrieval_weights.vector}`,
      note: 'Inert on the shipped Top-K by construction, measured.',
    },
    { name: 'Parent-child retrieval', value: settings.use_parent_child ? 'on' : 'off', note: REINGEST },
    {
      name: 'Parent chunk size / overlap',
      value: `${settings.parent_chunk[0]} / ${settings.parent_chunk[1]}`,
      note: REINGEST,
    },
    {
      name: 'Child chunk size / overlap',
      value: `${settings.child_chunk[0]} / ${settings.child_chunk[1]}`,
      note: REINGEST,
    },
  ])
</script>

<h4 class="set-head">Trial settings</h4>
<div class="set-box">
  <div class="set-row">
    <p class="set-what set-hint">
      A change below works at once and ends when you restart the app. While one is on, the chat says
      so above the question box.
    </p>
    <button class="btn" type="button" onclick={resetSandbox} disabled={!changed} use:tooltip={changed ? 'Drop your trial settings and use the defaults again' : 'Nothing is changed'}>
      Back to defaults
    </button>
  </div>
  <div class="set-row" data-set="topk">
    <div class="set-what">
      <label class="set-name" for="topk">Top-K</label>
      <p class="set-hint">
        How many passages an answer is written from. The search keeps its {settings.candidate_k} best
        candidates for each question, so that is the most there is to choose from.
      </p>
    </div>
    <div class="set-control">
      <input
        id="topk"
        type="range"
        min="1"
        max={settings.candidate_k}
        value={effTopK}
        oninput={(e) => (overrides.top_k = difference(Number(e.currentTarget.value), settings.top_k))}
      />
      <span class="count">{effTopK} of {settings.candidate_k}</span>
    </div>
  </div>
  <div class="set-row" data-set="synthesis">
    <div class="set-what">
      <span class="set-name">Synthesis mode</span>
      <p class="set-hint">
        {effSynthesisMode === 'ai' ? 'A written answer, with citations.' : 'The passages found, with no written answer.'}
      </p>
    </div>
    <div class="set-choice" role="radiogroup" aria-label="Synthesis mode">
      <button type="button" role="radio" aria-checked={effSynthesisMode === 'ai'} onclick={() => (overrides.synthesis_mode = mode('ai'))} use:tooltip={'Write an answer from the passages found, with citations'}>AI</button>
      <button type="button" role="radio" aria-checked={effSynthesisMode === 'human'} onclick={() => (overrides.synthesis_mode = mode('human'))} use:tooltip={'Show the passages found, with no written answer'}>Human</button>
    </div>
  </div>
  <div class="set-row" data-set="multi-query">
    <div class="set-what">
      <label class="set-name" for="multi-query">Multi-query expansion</label>
      <p class="set-hint">Also search with reworded questions. Costs one extra LLM call.</p>
    </div>
    <input id="multi-query" class="set-switch" type="checkbox" checked={effMultiQuery} onchange={(e) => (overrides.use_multi_query = difference(e.currentTarget.checked, settings.use_multi_query))} />
  </div>
  <div class="set-row" data-set="evidence">
    <div class="set-what">
      <label class="set-name" for="reviewer-chars">Reviewer evidence</label>
      <p class="set-hint">Characters of each passage the reviewer reads, from 200 to 6,000.</p>
    </div>
    <div class="number">
      <input
        id="reviewer-chars"
        class="set-input"
        type="number"
        min="200"
        max="6000"
        step="100"
        value={effEvidence}
        onchange={(e) => setEvidence(e.currentTarget)}
      />
    </div>
  </div>
  <div class="set-row">
    <div class="set-what">
      <label class="set-name" for="chips-now">Contested and superseded chips, until you restart</label>
      <p class="set-hint">Experimental; not a measurement of your library.</p>
    </div>
    <input id="chips-now" class="set-switch" type="checkbox" checked={effMarkersEnabled} onchange={(e) => (overrides.epistemics_markers_enabled = difference(e.currentTarget.checked, settings.epistemics_markers_enabled))} />
  </div>
</div>

<h4 class="set-head">Answer epistemics</h4>
<div class="set-box">
  <div class="set-row" data-set="chips">
    <div class="set-what">
      <label class="set-name" for="chips-default">Show contested and superseded chips on sources</label>
      <p class="set-hint">
        Experimental, and saved as your default. The evaluation strip under an answer is always
        shown either way.
      </p>
      <!-- Off by default, and said plainly rather than left as a silent default (KI-33, ADR-041):
           a person turning this on deserves to know what they turn on, and one leaving it off that
           they are not missing a measurement. -->
      <p class="set-hint">
        <strong>Known limitation:</strong> these chips come from a stance pass that judges a topic
        <em>without reading the document</em>, has no “neutral” verdict, and can change its answer
        when the same pair appears in a different order. They are a prompt to go and look, not a
        finding. Off by default until that is rebuilt on evidence.
      </p>
      <div aria-live="polite">
        {#if markersError}<p class="set-err" role="alert">{markersError}</p>{/if}
      </div>
    </div>
    <input id="chips-default" class="set-switch" type="checkbox" checked={settings.epistemics_markers_enabled} disabled={markersBusy} onchange={(e) => void applyMarkersDefault(e.currentTarget)} />
  </div>
</div>

<h4 class="set-head">Locked defaults</h4>
<div class="set-box" data-set="locked">
  {#each locked as row (row.name)}
    <div class="set-row">
      <div class="set-what">
        <span class="set-name">{row.name}</span>
        {#if row.note}<p class="set-hint">{row.note}</p>{/if}
      </div>
      <div class="set-control">{row.value}</div>
    </div>
  {/each}
</div>
<p class="set-hint">Read-only: these change only when a measurement on the evaluation set supports it.</p>

<style>
  input[type='range'] {
    width: 11rem;
    max-width: 100%;
    accent-color: var(--accent);
  }
  .count {
    min-width: 4rem;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  .number {
    width: 7rem;
  }
</style>
