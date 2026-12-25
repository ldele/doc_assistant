<script lang="ts">
  // What indexing found, on one line above the abstract (ROADMAP 121,
  // docs/wireframes/document-page.md): the text check's word, what was found, and *Re-run…*. The
  // details keep their block below (`WhatIndexingFound`), which *Details* jumps to, so the abstract
  // is not pushed down. It also follows this document's re-run: the dialog closes when it starts,
  // so waiting, running, and what went wrong are said here, and *Report…* opens what each part did.
  //
  // The re-run is read with the indexing run the app already watches (`ingestRun`): while the list
  // runs, once when it ends, and once on opening. Nothing is asked while nothing runs.
  import { untrack } from 'svelte'
  import type { DocumentRerun, LibraryDocument } from '../../lib/core/types'
  import { getDocumentRerun } from '../../lib/core/api'
  import { ingestRun, openIndexing } from '../../lib/core/ingest.svelte'
  import { foundLine } from '../../lib/library/documentpage'
  import type { RecordView } from '../../lib/library/extractionRecord'
  import { rerunLabel, rerunLine } from '../../lib/library/reingest'
  import { openRerun, openRerunReport } from '../../lib/library/reingest.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  let {
    docId,
    doc,
    record,
    onRerunDone,
  }: {
    docId: string
    doc: LibraryDocument | null
    /** What `WhatIndexingFound` read; null until it has, or when it could not. */
    record: RecordView | null
    /** This document's re-run ended while the page was open: the parts it ran. */
    onRerunDone: (parts: string[]) => void
  } = $props()

  let status = $state<DocumentRerun | null>(null)

  const busyList = $derived(ingestRun.status?.state === 'running')
  let token = 0
  $effect(() => {
    const id = docId
    void ingestRun.completedRuns
    if (busyList) void ingestRun.status
    const mine = ++token
    void (async () => {
      try {
        const next = await getDocumentRerun(id)
        if (mine !== token) return
        const before = untrack(() => status)
        status = next
        const ended = next.report?.finished_at ?? null
        if (before?.document_id === id && ended !== null && ended !== (before.report?.finished_at ?? null)) {
          onRerunDone(next.report?.parts ?? [])
        }
      } catch {
        // The line keeps what it last knew; the next poll asks again.
      }
    })()
  })

  const mine = $derived(status?.document_id === docId ? status : null)
  const rerun = $derived(rerunLine(mine))
  const found = $derived(foundLine(doc?.health ?? null, record))
  const report = $derived(mine?.report?.finished_at ? mine.report : null)

  // Instant, as the page's index jumps.
  function toDetails(): void {
    document.getElementById('doc-found')?.scrollIntoView({ block: 'start' })
  }

  function showReport(): void {
    if (!report) return
    openRerunReport({ name: rerunLabel(doc), finishedAt: report.finished_at, outcomes: report.outcomes })
  }
</script>

<div class="line">
  <p role="status">
    {#if rerun?.busy}
      {rerun.text}
    {:else}
      <span class:look={found.flagged}>{found.text}</span>
      {#if found.look}<span class="look"><Icon name="triangle-alert" size={12} /> {found.look}</span>{/if}
      {#if rerun}<span class="look"><Icon name="triangle-alert" size={12} /> {rerun.text}</span>{/if}
    {/if}
  </p>
  <span class="acts">
    {#if rerun?.busy}
      <button class="btn" type="button" onclick={openIndexing} use:tooltip={'Open the indexing screen, where this re-run is in the list'}>Show the list</button>
    {:else}
      <button class="btn" type="button" onclick={toDetails} use:tooltip={'Go to what indexing found in this document, further down'}>Details</button>
    {/if}
    {#if report && !rerun?.busy}
      <button class="btn" type="button" onclick={showReport} use:tooltip={'Open what each part of the last re-run did'}>Report…</button>
    {/if}
    <button class="btn" type="button" onclick={() => openRerun([docId], rerunLabel(doc))} use:tooltip={'Choose what to read again in this document'}>
      <Icon name="rotate-ccw" size={13} /> Re-run…
    </button>
  </span>
</div>

<style>
  .line {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem var(--space-3);
    margin-top: var(--space-2);
  }
  p {
    flex: 1 1 16rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.1rem 0.6rem;
    margin: 0;
    font-size: var(--text-sm);
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
  .look {
    color: var(--warn-fg);
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1);
  }
</style>
