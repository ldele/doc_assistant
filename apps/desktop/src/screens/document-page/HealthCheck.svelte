<script lang="ts">
  // Why this document is *healthy*, *marginal* or *broken* (ROADMAP 121): the word's meaning, the
  // reasons for this document, what was measured, and what the check does not do. The sentences are
  // the backend's (`doc_assistant.ingest.health`), worked out from the stored passages when the page
  // opens, so it answers for documents indexed before the reasons were shown.
  import { untrack } from 'svelte'
  import type { DocumentHealthReply, LibraryDocument } from '../../lib/core/types'
  import { getDocumentHealth } from '../../lib/core/api/documentHealth'
  import { measuredLine, reasonsLead, verdictLine } from '../../lib/library/health'

  let {
    docId,
    listed,
  }: {
    docId: string
    /** This document's row in the library list: a new one means it may have been read again. */
    listed: LibraryDocument | null
  } = $props()

  let reply = $state<DocumentHealthReply | null>(null)
  let failed = $state(false)

  let token = 0
  $effect(() => {
    const id = docId
    void listed
    untrack(() => {
      failed = false
      if (reply?.health.document_id !== id) reply = null
    })
    const mine = ++token
    void (async () => {
      try {
        const got = await getDocumentHealth(id)
        if (mine === token) reply = got
      } catch {
        if (mine === token) failed = true
      }
    })()
  })
</script>

{#if failed}
  <p class="muted line">Why this document has its health word is unavailable right now.</p>
{:else if reply}
  {@const h = reply.health}
  {@const lead = reasonsLead(h)}
  {@const measured = measuredLine(h)}
  <div class="health">
    <p class="line">{verdictLine(h, reply.words.meanings)}</p>
    {#if lead}<p class="line">{lead}</p>{/if}
    {#if h.reasons.length > 0}
      <ul>
        {#each h.reasons as reason (reason)}<li>{reason}</li>{/each}
      </ul>
    {/if}
    {#if measured}<p class="muted line">{measured}</p>{/if}
    <p class="muted line">{reply.words.about}</p>
  </div>
{/if}

<style>
  .health {
    max-width: 52rem;
    margin-bottom: var(--space-2);
  }
  .line {
    margin: 0 0 0.25rem;
    font-size: var(--text-sm);
    line-height: 1.45;
  }
  ul {
    margin: 0 0 0.35rem;
    padding-left: 1.1rem;
    font-size: var(--text-sm);
  }
</style>
