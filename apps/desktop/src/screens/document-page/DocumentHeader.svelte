<script lang="ts">
  // The document page's header (docs/wireframes/document-page.md): what the document is, before how
  // it was indexed. Title, authors and year, with the *Edit* menu beside the title, what
  // indexing found on one line (ROADMAP 121), the abstract it prints, its keywords on one line, then
  // the file. It is the block the page's index calls *About*, and carries that block's `doc-about`
  // anchor; the other anchors stay with the block order in DocumentPage.
  //
  // Title to file come from the document summary the Library list already holds (`doc`), so they are
  // there at once. The abstract is read from the extracted text on request; when none is found the
  // header says so, never a guess (`doc_assistant.library.abstract`).
  import { untrack } from 'svelte'
  import type { DocumentAbstract, LibraryDocument } from '../../lib/core/types'
  import { getDocumentAbstract } from '../../lib/core/api'
  import { byline, editedLine, keywordsThatFit, noAbstractLine } from '../../lib/library/documentpage'
  import { openEditMetadata } from '../../lib/library/documents.svelte'
  import type { RecordView } from '../../lib/library/extractionRecord'
  import { metaLine } from '../../lib/library/library'
  import { rerunLabel } from '../../lib/library/reingest'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import type { SourceMode } from '../../lib/library/sourceviewer'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'
  import EditMenu from './EditMenu.svelte'
  import IndexingLine from './IndexingLine.svelte'
  import LookHere from './LookHere.svelte'

  let {
    docId,
    doc,
    source,
    pageBeside,
    fileGone,
    record,
    onRerunDone,
    abstractState = $bindable(),
  }: {
    docId: string
    /** The open document's list summary; null when it is not in the loaded library list. */
    doc: LibraryDocument | null
    /** What *Source* can show of the file, and whether its first page is beside this header. */
    source: SourceMode
    pageBeside: boolean
    /** Why the document's file cannot be opened; null when it can, or before that is known. */
    fileGone: string | null
    /** What the block below read of the document's extraction, for the line above the abstract. */
    record: RecordView | null
    onRerunDone: (parts: string[]) => void
    /** `loading` until the abstract is read; `failed` when the engine did not answer. */
    abstractState: DocumentAbstract['state'] | 'loading' | 'failed'
  } = $props()

  let abstract = $state<DocumentAbstract | null>(null)
  let allKeywords = $state(false)
  let width = $state(0)

  const by = $derived(byline(doc?.authors ?? null, doc?.year ?? null))
  const edited = $derived(editedLine(doc?.edited_fields ?? []))
  const keywords = $derived(doc?.keywords ?? [])
  const fits = $derived(keywordsThatFit(keywords, width))
  const anyCut = $derived(abstract?.parts.some((p) => p.cut) ?? false)

  let token = 0
  $effect(() => {
    const id = docId
    void doc
    untrack(() => {
      if (abstract?.document_id !== id) {
        abstract = null
        abstractState = 'loading'
        allKeywords = false
      }
    })
    const mine = ++token
    void (async () => {
      try {
        const a = await getDocumentAbstract(id)
        if (mine !== token) return
        abstract = a
        abstractState = a?.state ?? 'none'
      } catch {
        if (mine === token) abstractState = 'failed'
      }
    })()
  })
</script>

<header class="dochead" id="doc-about" bind:clientWidth={width}>
  <div class="titlerow">
    <h2>{doc?.title ?? doc?.filename ?? 'Document'}</h2>
    <EditMenu
      section="About"
      items={[
        { label: 'Edit metadata…', tip: 'Write the title, authors or year yourself; a re-run keeps what you write', run: () => openEditMetadata(docId), off: doc === null },
        { label: 'Re-run…', tip: 'Choose what to read again in this document', run: () => openRerun([docId], rerunLabel(doc)), off: false },
      ]}
    />
  </div>
  {#if by.full}
    <p class="by" use:tooltip={by.full}>{by.text}</p>
  {:else}
    <p class="by" class:muted={!by.text}>{by.text || 'No authors or year known'}</p>
  {/if}
  {#if edited}<p class="muted small">{edited}</p>{/if}
  <LookHere {docId} name={doc?.title ?? doc?.filename ?? 'Document'} />
  <IndexingLine {docId} {doc} {record} {onRerunDone} />
  {#if fileGone}
    <p class="gone small" role="status">
      <Icon name="triangle-alert" size={13} />
      <span>{fileGone} The document can still be read and searched here.</span>
    </p>
  {/if}

  {#if abstract?.state === 'found'}
    <h3>Abstract</h3>
    <div class="abstract">
      {#each abstract.parts as p, i (i)}
        <p>{#if p.label}<strong>{p.label}.</strong>{' '}{/if}{p.text}{#if p.cut}{' '}[…]{/if}</p>
      {/each}
    </div>
    {#if anyCut}
      <p class="muted small">[…] marks a sentence that could not be followed past the page break. The document has the rest.</p>
    {/if}
  {:else if abstractState === 'failed'}
    <p class="muted small">The abstract could not be read right now.</p>
  {:else if abstractState !== 'loading' && abstractState !== 'found'}
    <p class="muted small">{noAbstractLine(abstractState, pageBeside, source)}</p>
  {/if}

  {#if keywords.length > 0}
    <p class="muted small keywords">
      <span>{(allKeywords ? keywords : keywords.slice(0, fits)).join(' · ')}</span>
      {#if fits < keywords.length}
        <button
          class="btn"
          type="button"
          aria-expanded={allKeywords}
          onclick={() => (allKeywords = !allKeywords)}
          use:tooltip={allKeywords ? 'Show one line of keywords' : 'Show every keyword'}
        >{allKeywords ? 'Fewer' : `${keywords.length - fits} more`}</button>
      {/if}
    </p>
  {/if}
  {#if doc}
    <p class="muted small">
      {metaLine([
        doc.filename,
        doc.format,
        doc.page_count != null && `${doc.page_count.toLocaleString('en-US')} ${doc.page_count === 1 ? 'page' : 'pages'}`,
      ])}
    </p>
  {:else}
    <!-- Inform, don't block: the blocks below key off the id and still render. -->
    <p class="muted small">This document isn’t in the loaded library list.</p>
  {/if}
</header>

<style>
  /* flow-root: the header keeps to the left of the first page rather than flowing round it. */
  .dochead {
    display: flow-root;
    scroll-margin-top: 0.5rem;
  }
  h2 {
    margin: 0;
    font-size: 1.35rem; /* off the scale on purpose: a document's own title (ui-rules.allow.ts) */
    line-height: 1.25;
    overflow-wrap: anywhere;
    font-family: var(--font-serif);
  }
  h3 {
    margin: 0.9rem 0 0.2rem;
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
  .titlerow {
    display: flex;
    align-items: flex-start;
    gap: var(--space-3);
  }
  .by {
    margin: 0.35rem 0 0;
    font-size: var(--text-md);
  }
  /* About 90 characters a line on a wide window without the page beside it. */
  .abstract {
    max-width: 52rem;
  }
  .abstract p {
    margin: 0 0 0.45rem;
    font-size: var(--text-md);
    line-height: 1.5;
    overflow-wrap: anywhere;
  }
  .small {
    margin: 0.45rem 0 0;
    font-size: var(--text-meta);
    overflow-wrap: anywhere;
  }
  .gone {
    display: flex;
    align-items: baseline;
    gap: 0.4rem;
    max-width: 52rem;
    color: var(--warn-fg);
  }
  .keywords {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.2rem 0.6rem;
  }
</style>
