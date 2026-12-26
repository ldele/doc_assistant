<script lang="ts">
  // The document page's index (ADR-063 choice 5): a pill per block — About, Connections,
  // Chunks, Figures, References — that jumps to it, then *Source* (the source pane beside the
  // page) at the trailing end. *Re-run…* is on the indexing line under the title (ROADMAP 121). It sits above the
  // document, outside its scrolling area. The list of blocks and the anchors it jumps to are
  // DocumentPage's (the block order); *Source* writes DocumentPage's split state, bound here.
  import Icon from '../../shell/Icon.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    blocks,
    viewerOpen = $bindable(),
    viewerPage = $bindable(),
  }: {
    /** The blocks in page order: each `id` is an element id on the page. */
    blocks: { id: string; label: string }[]
    /** Whether the source pane is open; closing it forgets the page it was asked for. */
    viewerOpen: boolean
    viewerPage: number | null
  } = $props()

  // Instant, not smooth: with Chunks expanded the document view can be tens of thousands of
  // pixels tall, and smooth-scrolling that distance is a multi-second animation, not a jump.
  function jumpTo(id: string): void {
    document.getElementById(id)?.scrollIntoView({ block: 'start' })
  }
</script>

<!-- The index sits above the document and *outside* the scrolling area: as a sticky strip
     inside it, it passed over the text as the reader scrolled. Here it stays put under the
     breadcrumb band and never covers anything. -->
<!-- ADR-063 choice 5: the index is navigation and keeps its pills; *Source* (opens the source
     pane) is an action, so it is an ordinary button, outside the index's nav and at the strip's
     trailing end. -->
<div class="blockbar">
  <nav class="blocknav" aria-label="Jump to a section of this document">
    {#each blocks as b (b.id)}
      <button class="pill" type="button" onclick={() => jumpTo(b.id)} use:tooltip={'Scroll the page to this section'}>{b.label}</button>
    {/each}
  </nav>
  <div class="docacts">
    <button
      class="btn"
      type="button"
      aria-pressed={viewerOpen}
      onclick={() => {
        viewerOpen = !viewerOpen
        if (!viewerOpen) viewerPage = null
      }}
      use:tooltip={viewerOpen ? 'Hide the document beside this page' : 'Show the document itself beside this page'}
    >
      <Icon name="book-open" size={13} /> Source
    </button>
  </div>
</div>

<style>
  /* The strip is what makes the fixed block order navigable rather than merely present. It sits
     outside `.scroller`, so it is always there and never passes over the text. */
  .blockbar {
    flex: none;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    /* Equal room above and below: with none above, the pills sat on the header's rule. */
    padding: 0.45rem 0;
    border-bottom: 1px solid var(--border);
  }
  .blocknav {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem;
  }
  .docacts {
    display: flex;
    gap: var(--space-2);
    margin-left: auto;
  }
  .pill {
    background: none;
    border: 1px solid var(--control-border);
    border-radius: 999px;
    padding: 0.1rem 0.6rem;
    font: inherit;
    font-size: var(--text-meta);
    color: var(--fg-2);
    cursor: pointer;
  }
  .pill:hover {
    color: var(--fg);
    border-color: var(--accent);
  }
</style>
