<script lang="ts">
  // Marking the reference list (ADR-077, docs/wireframes/mark-the-reference-list.md S2 and S3): the
  // two presses, then what was read, before anything is kept. The page to press on is in *Source*,
  // beside this card; the state both share is `marking.svelte.ts`.
  import { tick } from 'svelte'
  import { listAgainstNow, listDoubts, listTitle, previewRows } from '../../lib/library/marking'
  import {
    chooseFirstAgain,
    keepList,
    marking,
    readInColumns,
    startMarking,
    stopMarking,
  } from '../../lib/library/marking.svelte'
  import { printedText } from '../../lib/library/references'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  let {
    docId,
    pageOpen,
    onShowPage,
    onKept,
  }: {
    docId: string
    /** Whether *Source* is open beside this card. */
    pageOpen: boolean
    onShowPage: () => void
    /** The document has another reference list now. */
    onKept: () => void
  } = $props()

  let card = $state<HTMLElement>()
  let all = $state(false)

  const tried = $derived(marking.tried)
  const rows = $derived(tried === null ? [] : all ? tried.entries.map((_, i) => i) : previewRows(tried.entries))
  const doubts = $derived(tried === null ? [] : listDoubts(tried))
  // A page that is a picture has nothing to press, and saying nothing would read as a fault.
  const noWords = $derived(marking.entries !== null && !marking.entries.has_words)

  // The menu that starts this can be far from the card, and *Source* opening beside it moves the
  // whole page: bring it into view when it is drawn, and again once the page to press on is.
  $effect(() => {
    const el = card
    void marking.ask
    if (!el) return
    void tick().then(() =>
      requestAnimationFrame(() => {
        el.scrollIntoView({ block: 'start' })
        el.focus({ preventScroll: true })
      }),
    )
  })

  async function use(): Promise<void> {
    if (await keepList()) onKept()
  }
</script>

<section class="mark" aria-labelledby="mark-h" tabindex="-1" bind:this={card}>
  {#if marking.step === 'review' && tried !== null}
    <h3 id="mark-h" role="status">{listTitle(tried)}</h3>
    <p class="muted">{listAgainstNow(tried)}</p>
    {#each doubts as doubt (doubt)}
      <p class="doubt"><Icon name="triangle-alert" size={13} /> <span>{doubt}</span></p>
    {/each}
    <div class="cols" role="group" aria-label="Columns on the page">
      <span class="muted">Columns on the page</span>
      {#each [1, 2, 3] as c (c)}
        <button
          class="btn"
          type="button"
          aria-pressed={tried.columns === c}
          disabled={marking.busy}
          onclick={() => void readInColumns(c)}
          use:tooltip={c === 1 ? 'Read the page as one column' : `Read the page as ${c} columns, left to right`}>{c}</button
        >
      {/each}
      <span class="muted">Wrong count? Try another.</span>
    </div>
    <ol class="rows">
      {#each rows as i, k (i)}
        {@const e = tried.entries[i]}
        <li class:changed={e.change !== null} class:after-cut={k > 0 && rows[k - 1] !== i - 1}>
          <span class="num">{e.number ?? ''}</span>
          <span>{printedText({ raw_text: e.text, number: e.number }) ?? ''}</span>
          {#if e.change !== null}<span class="what">{e.change === 'new' ? 'New' : 'Right number'}</span>{/if}
        </li>
      {/each}
    </ol>
    {#if rows.length < tried.entries.length || all}
      <button class="btn" type="button" aria-expanded={all} onclick={() => (all = !all)} use:tooltip={all ? 'Show only the ends and what changes' : 'List every entry that was read'}
        >{all ? 'Show fewer' : `Show all ${tried.entries.length.toLocaleString('en-US')}`}</button
      >
    {/if}
    <p class="muted">Your PDF is not changed. The place is kept, and used again each time this paper is re-read.</p>
    {#if marking.error}<p class="small-err" role="alert">{marking.error}</p>{/if}
    <div class="acts">
      <button class="btn btn-primary" type="button" disabled={marking.busy} onclick={() => void use()} use:tooltip={'Show this list from now on, and match it to your library'}>Use this list</button>
      <button class="btn" type="button" disabled={marking.busy} onclick={() => void startMarking(docId)} use:tooltip={'Press the first and the last entry again'}>Mark it again</button>
      <button class="btn" type="button" onclick={stopMarking} use:tooltip={'Keep the list the app has now'}>Cancel</button>
    </div>
  {:else}
    <h3 id="mark-h">Mark the reference list</h3>
    <ol class="steps" role="status">
      <li class:now={marking.step === 'first'}>
        {#if marking.first}
          <span>First entry, page {marking.first.press.page}: {marking.first.text}</span>
        {:else}
          <span>Press the first entry of the list, on the page</span>
        {/if}
      </li>
      <li class:now={marking.step === 'last'}>{marking.first ? 'Now press the last entry of the list' : 'Then press its last entry'}</li>
    </ol>
    {#if marking.busy}
      <p class="muted">{marking.first ? 'Reading the list…' : 'Finding the page the list starts on…'}</p>
    {:else if noWords}
      <p class="doubt"><Icon name="triangle-alert" size={13} /> <span>This page is a picture: it has no words to press.</span></p>
    {:else}
      <p class="muted">{marking.first ? 'Go to the page where the list ends. The list below is the one the app has now, to compare.' : 'Not the right page? Go to it in Source.'}</p>
    {/if}
    {#if marking.error}<p class="small-err" role="alert">{marking.error}</p>{/if}
    <div class="acts">
      {#if !pageOpen && marking.ask}
        <button class="btn btn-primary" type="button" onclick={onShowPage} use:tooltip={'Open the paper beside this page, to press the entries'}>Show the page</button>
      {/if}
      {#if marking.first}
        <button class="btn" type="button" disabled={marking.busy} onclick={chooseFirstAgain} use:tooltip={'Forget the first entry and press another'}>Choose the first again</button>
      {/if}
      <button class="btn" type="button" onclick={stopMarking} use:tooltip={'Keep the list the app has now'}>Cancel</button>
    </div>
  {/if}
</section>

<style>
  .mark {
    margin-top: 1.25rem;
    padding: var(--space-3);
    border: 1px solid var(--accent);
    border-radius: 10px;
    background: var(--surface);
    scroll-margin-top: 0.5rem;
  }
  .mark:focus {
    outline: none;
  }
  h3 {
    margin: 0;
    font-size: var(--text-title);
    font-family: var(--font-serif);
  }
  p {
    margin: var(--space-2) 0;
    font-size: var(--text-sm);
    line-height: 1.45;
  }
  .doubt {
    display: flex;
    align-items: baseline;
    gap: 0.35rem;
    color: var(--warn-fg);
  }
  .steps {
    margin: var(--space-2) 0;
    padding-left: 1.6rem;
    font-size: var(--text-md);
    line-height: 1.45;
  }
  .steps li {
    padding: var(--space-1) var(--space-2);
    border-radius: 6px;
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .steps .now {
    background: var(--mark-bg);
    color: var(--fg);
  }
  .steps span {
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .cols,
  .acts {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    margin: var(--space-3) 0;
    font-size: var(--text-sm);
  }
  .acts {
    margin-bottom: 0;
  }
  .rows {
    list-style: none;
    margin: 0 0 var(--space-2);
    padding: 0;
    font-size: var(--text-sm);
    line-height: 1.45;
  }
  .rows li {
    display: grid;
    grid-template-columns: 2.6rem minmax(0, 1fr) auto;
    gap: var(--space-2);
    padding: var(--space-1) var(--space-2);
    border-top: 1px solid var(--border);
    overflow-wrap: anywhere;
  }
  /* Rows left out between two shown ones. */
  .rows .after-cut {
    border-top: 3px double var(--control-border);
  }
  .rows .changed {
    background: var(--mark-bg);
  }
  .num {
    color: var(--fg-2);
    font-variant-numeric: tabular-nums;
  }
  .what {
    font-size: var(--text-meta);
    white-space: nowrap;
  }
</style>
