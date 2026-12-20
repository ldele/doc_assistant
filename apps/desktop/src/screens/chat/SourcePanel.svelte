<script lang="ts">
  import type { SourceView } from '../../lib/core/types'
  import SourceCard from './SourceCard.svelte'
  import Icon from '../../shell/Icon.svelte'
  import Dialog from '../../shell/Dialog.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import { openCount } from '../../lib/shell/dialogs'

  // Two shapes (ADR-063, amended 2026-12-20). On a narrow window, a side panel on the shared frame
  // (shell/Dialog.svelte), like Settings: the slide, the backdrop, Esc and the Tab trap are the
  // frame's. On a wide one (`docked`), a column beside the answer, not a dialog: nothing is dimmed,
  // the answer stays readable and clickable, Tab moves between the two, and Esc or x closes it.
  // The resize handle is this panel's own in both.

  let {
    sources,
    onClose,
    onOpenInDocument = null,
    docked = false,
  }: {
    /** The passages to show: a citation's one, or every passage a clicked claim cites, in its
     *  order (0.8.0 walk, item 25). Never empty: App does not open the panel for none. */
    sources: SourceView[]
    onClose: () => void
    /** Open this citation's page in the Library (ROADMAP 18). Threaded from App, which owns
     *  cross-space navigation; null when the shell cannot offer it. */
    onOpenInDocument?: ((chunkKey: string) => void) | null
    /** A column beside the answer (a wide window) rather than a dialog over it. */
    docked?: boolean
  } = $props()

  // Resizable width (drag the left edge). Client-only view preference in localStorage, like the
  // sidebar width and the theme toggle. Clamped, and capped at 92vw so it can't cover the screen.
  const SOURCE_MIN = 320
  const SOURCE_MAX = 720
  function loadWidth(): number {
    try {
      const v = Number(localStorage.getItem('sourcePanelWidth'))
      return v >= SOURCE_MIN && v <= SOURCE_MAX ? v : 420
    } catch {
      return 420
    }
  }
  let width = $state(loadWidth())
  function startResize(e: PointerEvent): void {
    e.preventDefault()
    const cap = Math.min(SOURCE_MAX, window.innerWidth * 0.92)
    const onMove = (ev: PointerEvent) => {
      width = Math.min(cap, Math.max(SOURCE_MIN, window.innerWidth - ev.clientX))
    }
    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
      try {
        localStorage.setItem('sourcePanelWidth', String(Math.round(width)))
      } catch {
        /* ignore — width just won't persist */
      }
    }
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  const heading = $derived(
    sources.length === 1 ? `Source [${sources[0].n}]` : `Sources ${sources.map((s) => `[${s.n}]`).join(' ')}`,
  )

  let closeEl = $state<HTMLButtonElement | null>(null)

  // No input field here (unlike Settings), so land focus on the close control. The dialog hands
  // focus back when it closes; the column does the same itself, to the citation that opened it,
  // unless the reader has moved focus elsewhere since.
  let column = $state<HTMLElement | null>(null)
  $effect(() => {
    if (!docked) {
      closeEl?.focus()
      return
    }
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    closeEl?.focus()
    return () => {
      const here = document.activeElement
      if (opener?.isConnected && (here === document.body || here === null || column?.contains(here))) {
        opener.focus()
      }
    }
  })

  // Esc closes the column when no dialog is open above it and focus is not in a field, where Esc
  // belongs to the field (a rename, the question box).
  function onKey(e: KeyboardEvent): void {
    if (!docked || e.key !== 'Escape' || e.defaultPrevented || openCount() > 0) return
    const t = e.target
    if (t instanceof HTMLElement && (t.isContentEditable || t.closest('input, textarea, select'))) return
    onClose()
  }
</script>

<svelte:window onkeydown={onKey} />

{#snippet body()}
  <header>
    <strong>{heading}</strong>
    <button class="x" bind:this={closeEl} onclick={onClose} aria-label="Close" use:tooltip={'Close the source panel'}>
      <Icon name="x" />
    </button>
  </header>
  {#each sources as source, i (source.n)}
    {#if i > 0}<hr class="between" />{/if}
    <SourceCard {source} {onOpenInDocument} />
  {/each}
{/snippet}

{#if docked}
  <aside class="column" aria-label={heading} style="width: {width}px" bind:this={column}>
    <div
      class="resize-handle docked"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize source panel"
      onpointerdown={startResize}
    ></div>
    <div class="scroller">{@render body()}</div>
  </aside>
{:else}
  <Dialog shape="side" label={heading} width="min({width}px, 92vw)" slide={width} scroll {onClose}>
    {@render body()}
    {#snippet edge()}
      <div
        class="resize-handle"
        style="right: {width}px"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize source panel"
        onpointerdown={startResize}
      ></div>
    {/snippet}
  </Dialog>
{/if}

<style>
  /* The wide window's column: the viewport's last item, the height of the chat, scrolling alone.
     The answer beside it keeps whatever width is left (App.svelte, .viewport.docked). */
  .column {
    position: relative;
    flex: none;
    max-width: 45vw;
    height: 100%;
    background: var(--bg);
    border-left: 1px solid var(--border);
  }
  .scroller {
    height: 100%;
    overflow-y: auto;
    padding: 0 1.2rem 1.2rem;
  }
  .resize-handle.docked {
    position: absolute;
    left: 0;
    z-index: 1;
  }
  /* Drag the left edge to resize; sits just outside the panel's overflow so scrolling won't clip it. */
  .resize-handle {
    position: fixed;
    top: 0;
    bottom: 0;
    width: 6px;
    margin-right: -3px;
    cursor: col-resize;
    background: transparent;
    transition: background 0.15s ease;
  }
  .resize-handle:hover,
  .resize-handle:active {
    background: var(--accent);
    opacity: 0.5;
  }
  @media (max-width: 720px) {
    .resize-handle {
      display: none;
    }
  }
  header {
    position: sticky;
    top: 0;
    background: var(--bg);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 0 0.6rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.8rem;
  }
  /* Between two passages of one claim. */
  .between {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1rem 0;
  }
  .x {
    font: inherit;
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg-2);
    padding: 0.2rem 0.4rem;
    display: inline-flex;
    align-items: center;
  }
</style>
