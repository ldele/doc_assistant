<script lang="ts">
  // Moving in *Source*: first page, back, a page number to type, forward, last page, and the PDF's
  // own contents (docs/wireframes/mark-the-reference-list.md S2). The page itself is the pane's.
  import type { ContentsLine } from '../../lib/core/types'
  import { getSourceContents } from '../../lib/core/api'
  import { typedPage } from '../../lib/library/marking'
  import { canStep, clampPage } from '../../lib/library/sourceviewer'
  import { menuKeys } from '../../lib/shell/menu'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  let {
    docId,
    page,
    pageCount,
    onGoTo,
  }: { docId: string; page: number; pageCount: number | null; onGoTo: (page: number) => void } = $props()

  const back = $derived(canStep(page, pageCount, -1))
  const forward = $derived(canStep(page, pageCount, 1))

  let open = $state(false)
  let box = $state<HTMLElement>()
  let lines = $state<ContentsLine[] | null>(null)
  let failed = $state(false)
  $effect(() => {
    void docId
    open = false
    lines = null
  })

  async function toggle(): Promise<void> {
    open = !open
    if (!open || lines !== null) return
    const id = docId
    failed = false
    try {
      const got = await getSourceContents(id)
      if (id === docId) lines = got
    } catch {
      if (id === docId) failed = true
    }
  }

  function typed(field: HTMLInputElement): void {
    const wanted = typedPage(field.value)
    const target = wanted === null ? page : clampPage(wanted, pageCount)
    field.value = String(target)
    if (target !== page) onGoTo(target)
  }
</script>

<svelte:window onpointerdown={(e) => { if (open && !(e.target instanceof Node && box?.contains(e.target))) open = false }} />

<div class="nav" role="group" aria-label="Pages">
  <button class="btn" type="button" onclick={() => onGoTo(1)} disabled={!back} use:tooltip={back ? 'Go to the first page' : 'This is the first page'}>First</button>
  <button class="btn btn-icon" type="button" onclick={() => onGoTo(page - 1)} disabled={!back} aria-label="Previous page" use:tooltip={back ? 'Show the previous page' : 'This is the first page'}>
    <Icon name="arrow-left" size={13} />
  </button>
  <label>
    <input
      type="text"
      inputmode="numeric"
      aria-label="Page"
      value={page}
      onfocus={(e) => e.currentTarget.select()}
      onchange={(e) => typed(e.currentTarget)}
    />
    {#if pageCount}of {pageCount.toLocaleString('en-US')}{/if}
  </label>
  <button class="btn btn-icon" type="button" onclick={() => onGoTo(page + 1)} disabled={!forward} aria-label="Next page" use:tooltip={forward ? 'Show the next page' : 'This is the last page'}>
    <Icon name="arrow-right" size={13} />
  </button>
  <button class="btn" type="button" onclick={() => onGoTo(pageCount ?? page)} disabled={!forward || !pageCount} use:tooltip={forward ? 'Go to the last page' : 'This is the last page'}>Last</button>
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="contents" bind:this={box} onkeydown={(e) => { if (open && e.key === 'Escape') open = false }}>
    <button class="btn" type="button" aria-haspopup="menu" aria-expanded={open} onclick={() => void toggle()} use:tooltip={open ? 'Close the contents' : 'List the parts of this PDF, to go to one'}>Contents…</button>
    {#if open}
      <div class="parts" role="menu" aria-label="Contents of this PDF" tabindex="-1">
        {#if failed}
          <p>The contents could not be read right now.</p>
        {:else if lines === null}
          <p>Reading the contents…</p>
        {:else if lines.length === 0}
          <p>This PDF has no contents of its own.</p>
        {:else}
          <div use:menuKeys={() => (open = false)}>
            {#each lines as line, i (i)}
              <button
                class="cline"
                role="menuitem"
                type="button"
                style={`padding-left:${0.5 + 0.9 * (line.level - 1)}rem`}
                onclick={() => {
                  open = false
                  onGoTo(line.page)
                }}
                use:tooltip={`Go to page ${line.page}`}
              ><span>{line.title}</span><span class="muted">{line.page}</span></button>
            {/each}
          </div>
        {/if}
      </div>
    {/if}
  </div>
</div>

<style>
  .nav {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: var(--space-1);
  }
  label {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1);
    font-size: var(--text-meta);
    color: var(--fg-2);
    white-space: nowrap;
  }
  input {
    width: 3rem;
    min-height: 1.75rem;
    padding: 0 var(--space-1);
    border: 1px solid var(--field-border);
    border-radius: 7px;
    background: var(--surface);
    color: var(--fg);
    font: inherit;
    font-variant-numeric: tabular-nums;
    text-align: center;
  }
  .contents {
    position: relative;
  }
  .parts {
    position: absolute;
    z-index: 30;
    right: 0;
    bottom: calc(100% + 4px);
    width: 20rem;
    max-width: calc(100vw - 2rem);
    max-height: 50vh;
    overflow-y: auto;
    padding: var(--space-1);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    box-shadow: var(--shadow-2);
    font-size: var(--text-sm);
  }
  .parts p {
    margin: var(--space-2);
    color: var(--fg-2);
  }
  .cline {
    display: flex;
    justify-content: space-between;
    gap: var(--space-2);
    width: 100%;
    min-height: 28px;
    padding: var(--space-1) var(--space-2);
    border: none;
    border-radius: 6px;
    background: none;
    color: var(--fg);
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .cline:hover {
    background: var(--surface-2);
  }
</style>
