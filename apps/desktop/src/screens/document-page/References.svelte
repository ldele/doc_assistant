<script lang="ts">
  // The References block — the paper's own bibliography, at the bottom of the document view
  // (user request 2026-08-09). Distinct from Connections above it: Connections is what this
  // document is *near* (semantic neighbours) and who cites it; this is what it *cites*.
  //
  // Three rules the panel exists to honour:
  //  1. Every extracted reference is listed, in the paper's order, including the ones the reader
  //     could not split — a bibliography with its failures removed would misstate what the paper
  //     cites. `lib/library/references.ts` decides what a row shows.
  //  2. A reference that resolved to a document in the library is a link that opens it.
  //  3. Nothing goes to the web until *Find on the web* is pressed, and then the person's own
  //     browser opens the page (docs/security.md).
  //
  // Read-only and advisory: a load failure degrades to one quiet line, never blocking the view.
  import type { DocReferences, LibraryDocument } from '../../lib/core/types'
  import { getDocumentReferences, useOwnReferenceList } from '../../lib/core/api'
  import { openReferencePage } from '../../lib/core/tauri'
  import { dateOf } from '../../lib/library/extractionRecord'
  import { placeLine } from '../../lib/library/marking'
  import { listNote, numberGaps, referenceRow, webButton } from '../../lib/library/references'
  import { rerunLabel } from '../../lib/library/reingest'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import EditMenu from './EditMenu.svelte'

  let {
    docId,
    doc,
    markList,
    version,
    onOwnList,
    onOpenDocument,
    data = $bindable(),
  }: {
    docId: string
    doc: LibraryDocument | null
    /** *Mark the list…*, as the menu shows it. */
    markList: { label: string; tip: string; run: () => void; off: boolean }
    /** Goes up when the list changed: it is read again, and the one on screen stays until then. */
    version: number
    /** The mark was dropped. */
    onOwnList: () => void
    onOpenDocument?: (id: string) => void
    data: DocReferences | null
  } = $props()

  let error = $state<string | null>(null)
  let asPrinted = $state(false)
  let webError = $state<string | null>(null)
  let ownError = $state<string | null>(null)

  const rows = $derived(
    (data?.references ?? []).map((ref) => ({
      ref,
      row: referenceRow(ref, asPrinted),
      web: webButton(ref),
    })),
  )
  // A list cut for its length skips numbers of its own accord.
  const gaps = $derived(
    data && data.shown === data.total ? numberGaps(rows.map((r) => r.row.number)) : new Map<number, string>(),
  )
  const numbered = $derived(rows.some((r) => r.row.number !== null))
  const unsplit = $derived(
    (data?.references ?? []).filter((r) => !r.split && r.document_id === null).length,
  )

  // Last-write-wins token, mirroring Connections/Figures' own load guards.
  let token = 0
  let shownFor = ''
  $effect(() => {
    const id = docId
    void version
    if (id !== shownFor) data = null
    shownFor = id
    error = null
    webError = null
    ownError = null
    if (!id) return
    const mine = ++token
    void (async () => {
      try {
        const d = await getDocumentReferences(id)
        if (mine === token) data = d
      } catch (e) {
        if (mine === token) error = String(e)
      }
    })()
  })

  // The way back needs no question: the place can be marked again in two presses.
  async function ownList(): Promise<void> {
    ownError = null
    try {
      await useOwnReferenceList(docId)
      onOwnList()
    } catch (e) {
      ownError = e instanceof Error ? e.message : String(e)
    }
  }

  async function openWeb(url: string): Promise<void> {
    webError = null
    try {
      await openReferencePage(url)
    } catch {
      webError = 'Your browser could not be opened.'
    }
  }
</script>

<section class="refs" aria-label="References">
  <div class="head">
    <h3>
      References
      {#if data && data.total > 0}
        <span class="howmany">
          {data.total.toLocaleString('en-US')}{#if data.in_library > 0}{` · ${data.in_library.toLocaleString('en-US')} in your library`}{/if}
        </span>
      {/if}
    </h3>
    {#if data && data.total > 0}
      <button
        class="btn btn-quiet"
        aria-pressed={asPrinted}
        use:tooltip={asPrinted
          ? 'Show each reference split into its parts again'
          : "Show each reference in the document's own words"}
        onclick={() => (asPrinted = !asPrinted)}>As printed</button
      >
    {/if}
    <EditMenu
      section="References"
      items={[
        markList,
        { label: 'Re-run…', tip: 'Read the references of this document again', run: () => openRerun([docId], rerunLabel(doc), ['references']), off: false },
        {
          label: 'Use the app’s own list',
          tip: data?.place ? 'Forget the place you marked and go back to the list the app finds by itself' : 'This is the app’s own list',
          run: () => void ownList(),
          off: !data?.place,
        },
      ]}
    />
  </div>

  {#if data?.place}
    <p class="note place">
      {data.place.lost ? 'The list you marked is not at its place any more, so this is the app’s own list.' : `${placeLine(data.place, dateOf(data.place.marked_at))}.`}
    </p>
  {/if}
  {#if ownError}<p class="note" role="alert">{ownError}</p>{/if}
  {#if error}
    <p class="note">References unavailable.</p>
  {:else if data === null}
    <p class="note">Loading…</p>
  {:else if data.total === 0}
    <!-- Honest empty: no bibliography was extracted from this document. Ordinary for a book,
         a scan, or any format whose references section the regex tier does not find. -->
    <p class="note">
      No references extracted from this document.{#if !markList.off}{' '}If it prints a list, <strong>Edit</strong> has <strong>Mark the list…</strong> to show the app where it is.{/if}
    </p>
  {:else}
    {#if webError}<p class="note" role="alert">{webError}</p>{/if}
    <ul class="list" class:numbered>
      {#each rows as { ref, row, web }, i (i)}
        {#if gaps.has(i)}<li class="gap">{gaps.get(i)}</li>{/if}
        <li>
          {#if numbered}<span class="num">{row.number ?? ''}</span>{/if}
          <div class="entry">
            {#if row.text !== null}
              <span class="printed">{row.text}</span>
              {#if !asPrinted}<span class="muted small">Not split into its parts</span>{/if}
            {:else}
              {#if row.byline}
                <span class="muted small" use:tooltip={row.allAuthors}>{row.byline}</span>
              {/if}
              <span class="titleline">
                {#if ref.document_id !== null}
                  <button
                    class="doclink"
                    use:tooltip={'Open this document in your library'}
                    onclick={() => onOpenDocument?.(ref.document_id ?? '')}
                  >
                    {row.title}
                  </button>
                {:else if row.title}
                  <span class="reftitle">{row.title}</span>
                {/if}
                {#if row.venue}<span class="venue">{row.venue}</span>{/if}
                {#if ref.document_id !== null}<span class="owned">In your library</span>{/if}
              </span>
            {/if}
          </div>
          {#if web}
            <button
              class="btn btn-quiet"
              aria-label={web.name}
              use:tooltip={web.hover}
              onclick={() => openWeb(web.url)}>{web.label} <span aria-hidden="true">↗</span></button
            >
          {/if}
        </li>
      {/each}
    </ul>
    <p class="note">{listNote(data.total, data.shown, unsplit)}</p>
  {/if}
</section>

<style>
  .refs {
    margin-top: 1.25rem;
  }
  .head {
    display: flex;
    align-items: baseline;
    gap: var(--space-2);
    margin-bottom: var(--space-1);
  }
  h3 {
    flex: 1;
    font-size: var(--text-md);
    margin: 0;
  }
  .howmany {
    font-weight: 400;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .note {
    margin: var(--space-2) 0 0;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .place {
    margin: 0 0 var(--space-2);
  }
  .list {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  /* One grid for every entry: its number, its words, its way to the web. A long list draws only
     the rows on screen (`content-visibility`); the height given is a row's usual one. */
  li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: start;
    gap: 0 var(--space-2);
    padding: var(--space-1) 0;
    border-top: 1px solid var(--border);
    font-size: var(--text-sm);
    line-height: 1.45;
    overflow-wrap: anywhere;
    content-visibility: auto;
    contain-intrinsic-size: auto 3.2rem;
  }
  li.gap {
    display: block;
    color: var(--warn-fg);
    font-size: var(--text-meta);
  }
  .numbered li {
    grid-template-columns: 2.6rem minmax(0, 1fr) auto;
  }
  .num {
    color: var(--fg-2);
    font-size: var(--text-meta);
    font-variant-numeric: tabular-nums;
    line-height: 1.7;
  }
  .entry {
    grid-column: -3;
    max-width: 80ch;
  }
  .small {
    display: block;
    font-size: var(--text-meta);
  }
  .titleline {
    display: block;
  }
  .venue {
    color: var(--fg-2);
    font-style: italic;
  }
  .venue:not(:first-child)::before {
    content: ' · ';
    font-style: normal;
  }
  .doclink {
    background: none;
    border: none;
    min-height: 24px;
    padding: 0;
    font: inherit;
    color: var(--accent);
    cursor: pointer;
    text-align: left;
    overflow-wrap: anywhere;
  }
  .doclink:hover {
    text-decoration: underline;
  }
  .owned {
    display: inline-block;
    font-size: var(--text-meta);
    color: var(--fg-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0 0.3rem;
    margin-left: var(--space-1);
  }
</style>
