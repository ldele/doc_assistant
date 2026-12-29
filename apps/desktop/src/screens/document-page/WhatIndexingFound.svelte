<script lang="ts">
  // What indexing found (0.9.0, docs/specs/ingestion-record.md; docs/wireframes/extraction-record.md
  // S2 and S3, approved as drawn): the document's extraction record, folded at the foot of the page.
  // Warnings first, each with the fix beside it, then one line per pass. It informs: every sentence is the
  // record's, and a button opens a fix (Re-run… with that part ticked, or Edit metadata), never
  // runs one. The text check comes first (`HealthCheck`), for every document. Never recorded, or
  // recorded for an earlier reading of the file: the record's part renders nothing; the line
  // above the abstract says which (`foundLine`). Shape and wording live in
  // `lib/library/extractionRecord.ts`, which is tested.
  import { untrack } from 'svelte'
  import type { DocumentExtractionRecord, LibraryDocument, RecordWarning } from '../../lib/core/types'
  import { getExtractionRecord } from '../../lib/core/api'
  import { factLines, fixFor, recordView, whenLine, type RecordView } from '../../lib/library/extractionRecord'
  import { openEditMetadata } from '../../lib/library/documents.svelte'
  import { rerunLabel } from '../../lib/library/reingest'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'
  import HealthCheck from './HealthCheck.svelte'

  let {
    docId,
    listed,
    markList,
    record = $bindable(),
    open = $bindable(),
  }: {
    docId: string
    /** This document's row in the library list. A new one means the list was refetched, which a
     *  finished re-run does, so the record may have changed. */
    listed: LibraryDocument | null
    /** *Mark the list…*, offered beside what is wrong with the references. */
    markList: { label: string; tip: string; run: () => void; off: boolean }
    /** What there is to show; null when it could not be read. */
    record: RecordView | null
    /** Folded until asked for: it stands at the foot of the page. */
    open: boolean
  } = $props()

  let data = $state<DocumentExtractionRecord | null | undefined>(undefined)
  let failed = $state(false)
  const view = $derived(recordView(data))
  const notes = $derived(view.kind === 'current' ? view.record.warnings.length : 0)
  $effect(() => {
    record = failed ? null : view
  })

  let token = 0
  $effect(() => {
    const id = docId
    void listed
    untrack(() => {
      failed = false
      if (data?.document_id !== id) data = undefined
    })
    if (!id) return
    const mine = ++token
    void (async () => {
      try {
        const d = await getExtractionRecord(id)
        if (mine === token) data = d
      } catch {
        if (mine === token) failed = true
      }
    })()
  })

  function rerun(parts: string[]): void {
    openRerun([docId], rerunLabel(listed), parts)
  }

  function fix(w: RecordWarning): void {
    const f = fixFor(w)
    if (f?.kind === 'rerun') rerun(f.parts)
    else if (f?.kind === 'metadata') openEditMetadata(docId)
  }
</script>

<section class="found" aria-labelledby="found-h">
  <h3 id="found-h">
    <button
      class="opener"
      type="button"
      aria-expanded={open}
      onclick={() => (open = !open)}
      use:tooltip={open ? 'Fold this section' : 'Show the text check, the notes and what each step of indexing gave'}
    >
      <Icon name={open ? 'chevron-down' : 'chevron-right'} size={13} />
      What indexing found
    </button>
    {#if notes > 0}<span class="tocheck">{notes} {notes === 1 ? 'note' : 'notes'}</span>{/if}
  </h3>
  <!-- Hidden, not left out: the text check is read with the page, so a jump here finds it whole. -->
  <div hidden={!open}>
    <HealthCheck {docId} {listed} />
    {#if failed}
      <p class="muted lead">What indexing found is unavailable right now.</p>
    {:else if view.kind === 'current'}
      {@const r = view.record}
      <p class="muted when">{whenLine(r)}</p>
      {#if r.warnings.length}
        <ul class="warnings">
          {#each r.warnings as w (w.id)}
            {@const f = fixFor(w)}
            <li>
              <span class="wtext"><Icon name="triangle-alert" size={13} /> {w.text}</span>
              <span class="wacts">
              {#if w.id.startsWith('references_')}
                <button class="btn" type="button" disabled={markList.off} onclick={markList.run} use:tooltip={markList.tip}>{markList.label}</button>
              {/if}
              {#if f?.kind === 'rerun'}
                <button class="btn" type="button" onclick={() => fix(w)} use:tooltip={'Open Re-run… with this part ticked'}>Re-run…</button>
              {:else if f?.kind === 'metadata'}
                <button class="btn" type="button" onclick={() => fix(w)} use:tooltip={'Fill in the missing details yourself'}>Edit metadata…</button>
              {/if}
              </span>
            </li>
          {/each}
        </ul>
      {/if}
      <dl class="facts">
        {#each factLines(r) as line (line.label)}
          <dt>{line.label}</dt>
          <dd>{line.text}</dd>
        {/each}
      </dl>
    {/if}
  </div>
</section>

<style>
  .found {
    margin-top: var(--space-3);
    padding: 0.6rem 0.85rem;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .opener {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1);
    min-height: 24px;
    padding: 0;
    border: none;
    background: none;
    color: inherit;
    font: inherit;
    cursor: pointer;
  }
  .wacts {
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: var(--space-1);
  }
  h3 {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin: 0;
    font-size: var(--text-md);
  }
  .lead,
  .when {
    margin: 0.2rem 0 0.5rem;
    font-size: var(--text-sm);
    line-height: 1.45;
  }
  .warnings {
    list-style: none;
    margin: 0 0 0.6rem;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }
  .warnings li {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-3);
    padding: 0.35rem 0.6rem;
    border: 1px solid var(--warn-border);
    border-radius: 8px;
    background: var(--warn-bg);
  }
  .wtext {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: var(--warn-fg);
    font-size: var(--text-md);
  }
  .facts {
    display: grid;
    grid-template-columns: 6.5rem 1fr;
    gap: 0.3rem var(--space-3);
    margin: 0;
    font-size: var(--text-md);
  }
  .facts dt {
    color: var(--fg-2);
  }
  .facts dd {
    margin: 0;
  }
</style>
