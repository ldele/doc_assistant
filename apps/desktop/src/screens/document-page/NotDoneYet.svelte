<script lang="ts">
  // Work not done yet for this document, or done before its text changed, on one line with one
  // button (docs/wireframes/document-page.md S1). It opens *Re-run…* with the parts ticked and runs
  // nothing itself. Findings are not here: they need the reader, so TextCheck and
  // WhatIndexingFound keep a box for them.
  import type { LibraryDocument, TextCheckState } from '../../lib/core/types'
  import { notDone } from '../../lib/library/documentpage'
  import type { RecordView } from '../../lib/library/extractionRecord'
  import { rerunLabel } from '../../lib/library/reingest'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    docId,
    listed,
    check,
    record,
  }: {
    docId: string
    listed: LibraryDocument | null
    /** What TextCheck and WhatIndexingFound read; null until they have an answer. */
    check: TextCheckState | null
    record: RecordView | null
  } = $props()

  const waits = $derived(notDone(check, record))
</script>

{#if waits}
  <div class="waits">
    <p class="muted">{waits.text}</p>
    <button class="btn" type="button" onclick={() => openRerun([docId], rerunLabel(listed), waits.parts)} use:tooltip={waits.tip}>Run them…</button>
  </div>
{/if}

<style>
  .waits {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-3);
    margin-top: var(--space-3);
    padding: 0.35rem 0.75rem;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
  }
  .waits p {
    margin: 0;
    font-size: var(--text-sm);
  }
  .waits .btn {
    flex: none;
  }
</style>
