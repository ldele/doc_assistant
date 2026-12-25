<script lang="ts">
  // The first page of the document, beside what it says it is about (docs/wireframes/
  // document-page.md S1, S2). Pressing it opens *Source* at page 1. It renders nothing for a
  // document without pages, one whose file cannot be reached, or a page that will not draw: the
  // *Source* pane is where the reason is told.
  import { untrack } from 'svelte'
  import type { SourceDocumentView } from '../../lib/core/types'
  import { getSourceDocumentView, sourcePageUrl } from '../../lib/core/api'
  import { sourceMode, unavailableMessage, type SourceMode } from '../../lib/library/sourceviewer'
  import { refreshMissing } from '../../lib/library/missing.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    docId,
    room,
    large,
    onOpen,
    mode = $bindable(),
    shown = $bindable(),
    gone = $bindable(),
  }: {
    docId: string
    /** There is width for a page beside the text. */
    room: boolean
    /** Large enough to read, for a document with no abstract to show. */
    large: boolean
    onOpen: () => void
    /** What can be shown of the file, and whether this page is on screen: the header words its
     *  line from them. */
    mode: SourceMode
    shown: boolean
    /** Why the file cannot be opened, in the server's words; null when it can. */
    gone: string | null
  } = $props()

  let view = $state<SourceDocumentView | null | undefined>(undefined)
  let broken = $state(false)

  let token = 0
  async function look(id: string): Promise<void> {
    const mine = ++token
    try {
      const v = await getSourceDocumentView(id)
      if (mine !== token) return
      const back = sourceMode(view) === 'unavailable' && sourceMode(v) !== 'unavailable'
      view = v
      if (back) void refreshMissing() // the mark on its tile goes too
    } catch {
      if (mine === token) broken = true
    }
  }
  $effect(() => {
    const id = docId
    untrack(() => {
      view = undefined
      broken = false
    })
    void look(id)
  })
  // The reader went to put the file back, or to connect a drive.
  function onfocus(): void {
    if (sourceMode(view) === 'unavailable') void look(docId)
  }

  $effect(() => {
    mode = sourceMode(view)
    gone = sourceMode(view) === 'unavailable' ? unavailableMessage(view) : null
    shown = room && !broken && sourceMode(view) === 'pages'
  })
</script>

<svelte:window {onfocus} />

{#if shown}
  <button class="firstpage" class:large type="button" onclick={onOpen} use:tooltip={'Open the document beside this page'}>
    <!-- 72 dpi is twice the small size; the default resolution is sharp at the large one. -->
    <img src={sourcePageUrl(docId, 1, large ? 0 : 72)} alt="First page of the document" onerror={() => (broken = true)} />
  </button>
{/if}

<style>
  /* A float, so what follows sits beside it and goes back to full width under it. */
  .firstpage {
    float: right;
    width: 300px;
    margin: 0 0 var(--space-3) var(--space-4);
    padding: 0;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    overflow: hidden;
    cursor: pointer;
    line-height: 0;
  }
  .firstpage.large {
    width: 480px;
  }
  .firstpage:hover {
    border-color: var(--accent);
  }
  .firstpage:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  /* Room is held at a page's shape until the image says its own, so nothing jumps. */
  img {
    width: 100%;
    height: auto;
    aspect-ratio: auto 17 / 22;
  }
</style>
