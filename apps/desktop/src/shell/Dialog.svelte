<script lang="ts">
  // The one dialog frame (ADR-063 choice 8): the backdrop, the frame, *Esc*, where focus starts,
  // *Tab* kept inside, and focus handed back on close. Every dialog in the app is one of these;
  // what it shows is its own (`children`). Until 2026-11-06 twenty components drew all of this
  // for themselves, with four looks of backdrop and an *Esc* guard per question they could open.
  //
  // Four shapes: a `card` centred on the screen (most dialogs), a `side` panel along the right
  // edge (a source), a `screen` that takes most of the window (Indexing), and a `window` with a
  // title strip and edges that resize it (Settings). The list of open dialogs
  // (lib/shell/dialogs.ts) decides which one *Esc* closes and puts a dialog opened from another
  // above it.
  //
  // A `window` opens in the middle, under the top bar, which on Windows is the app's own title bar.
  // Its backdrop covers the bar, window controls included, as every dialog's does (ADR-065 choice 6,
  // kept by the user on 2026-12-21: until then this one shape left the bar usable, interface review
  // item 9). Its strip carries `label` and the close button; a double-click on the strip
  // puts it back in the middle at its first size.
  //
  // Every shape but the side panel moves by its title row, which is its first child: the title, or
  // the row that holds it (ROADMAP 79). It is a pointer's convenience: each opens whole and usable
  // in the middle, and the next opening is in the middle again, so no key has to move it (WCAG 2.2
  // SC 2.5.7). A double or triple click still selects a title's words. Where it may go is
  // lib/shell/windowFrame.ts.
  import type { Snippet } from 'svelte'
  import { onDestroy, tick } from 'svelte'
  import { fade, fly } from 'svelte/transition'
  import {
    FOCUSABLE,
    closeDialog,
    frontFrame,
    isFront,
    layerOf,
    mayRestoreTo,
    openDialog,
    setFrame,
    wrapTab,
  } from '../lib/shell/dialogs'
  import {
    GRIPS,
    NARROW,
    type Grip,
    type Place,
    isDrag,
    keptInside,
    moved,
    onTitleRow,
    resized,
  } from '../lib/shell/windowFrame'
  import { tooltip } from '../lib/shell/tooltip'
  import Icon from './Icon.svelte'

  let {
    shape = 'card',
    role = 'dialog',
    label,
    labelledby,
    describedby,
    width = '31rem',
    height,
    top = false,
    padding,
    gap,
    scroll = false,
    slide = 760,
    locked = false,
    onClose,
    onEscape,
    frame = $bindable(null),
    children,
    edge,
  }: {
    shape?: 'card' | 'side' | 'screen' | 'window'
    /** `alertdialog` for a question that interrupts before an act (WAI-ARIA alert dialog). */
    role?: 'dialog' | 'alertdialog'
    label?: string
    labelledby?: string
    describedby?: string
    /** A card's widest, a side panel's width, a screen's widest, a window's first (any CSS length). */
    width?: string
    /** A card's tallest (default 90vh); a screen's height; a window's first. */
    height?: string
    /** A card near the top of the window rather than centred (a search). */
    top?: boolean
    padding?: string
    gap?: string
    /** A side panel that scrolls as a whole, rather than a part of it. */
    scroll?: boolean
    /** How far a side panel slides in from, in pixels. */
    slide?: number
    /** While true (a run in progress), *Esc* and a click on the backdrop do nothing. */
    locked?: boolean
    onClose: () => void
    /** What *Esc* does when it is not just closing: answering an open question first. */
    onEscape?: () => void
    frame?: HTMLDivElement | null
    children: Snippet
    /** Drawn above the frame, outside its scrolling: a side panel's resize handle. */
    edge?: Snippet
  } = $props()

  const id = openDialog()
  const layer = layerOf(id)
  const opener = typeof document === 'undefined' ? null : (document.activeElement as HTMLElement | null)

  const motion =
    typeof window === 'undefined' ||
    !window.matchMedia ||
    !window.matchMedia('(prefers-reduced-motion: reduce)').matches
  // Only the opening moves. Closing is at once: the reader has finished with the dialog, and a fade
  // kept the screen behind it out of reach for 150 ms more.
  const duration = $derived(!motion || shape === 'card' ? 0 : shape === 'side' ? 180 : 150)

  function enter(node: Element): ReturnType<typeof fly> {
    if (shape === 'side') return fly(node, { x: slide, opacity: 1, duration })
    return fade(node, { duration })
  }

  $effect(() => {
    setFrame(id, frame)
  })

  // Focus starts inside: on what the dialog's own content focused (a field, Cancel), else on the
  // frame, so *Tab* and *Esc* act on the dialog and not on what was focused behind it.
  $effect(() => {
    void tick().then(() => {
      if (frame && !frame.contains(document.activeElement)) frame.focus()
    })
  })

  onDestroy(() => {
    closeDialog(id)
    const front = frontFrame()
    if (mayRestoreTo(opener, front ? (o) => front.contains(o as Node) : null)) opener?.focus()
  })

  // Where it was moved to (a `window`: or resized to), or null for the middle at its first size.
  let place = $state<Place | null>(null)
  let scrim = $state<HTMLDivElement | null>(null)

  let stopDrag: (() => void) | null = null
  const narrow = (): boolean => window.matchMedia(NARROW).matches

  /** What a press on the title row belongs to, before moving the dialog. */
  const CONTROLS = 'a, button, input, select, textarea, label, summary, [role="option"]'

  function onTitle(e: MouseEvent): boolean {
    const row = frame?.firstElementChild
    if (shape === 'side' || !frame || !row || narrow() || (e.target as Element).closest(CONTROLS)) return false
    const bottom = row.getBoundingClientRect().bottom
    return onTitleRow(e.clientX, e.clientY, frame.getBoundingClientRect(), frame.clientWidth, bottom)
  }

  function grab(e: PointerEvent, grip: Grip | null): void {
    if (e.button !== 0 || !e.isPrimary || e.shiftKey || !frame || !scrim) return
    if (grip ? narrow() : !onTitle(e)) return
    if (grip) e.stopPropagation() // the top edge lies over the title row
    const held = frame
    const { x, y, width: w, height: h } = held.getBoundingClientRect()
    const from: Place = { x, y, w, h }
    const room = scrim.getBoundingClientRect()
    const startX = e.clientX
    const startY = e.clientY
    let dragging = false
    const follow = (ev: PointerEvent): void => {
      if (ev.pointerId !== e.pointerId) return
      const dx = ev.clientX - startX
      const dy = ev.clientY - startY
      if (!dragging && !isDrag(dx, dy)) return
      // Taken only once it is a drag: a captured pointer would keep a double-click from the strip.
      if (!dragging) held.setPointerCapture(e.pointerId)
      dragging = true
      place = grip ? resized(from, room, grip, dx, dy) : moved(from, room, dx, dy)
    }
    const stop = (): void => {
      window.removeEventListener('pointermove', follow)
      window.removeEventListener('pointerup', drop)
      window.removeEventListener('pointercancel', drop)
      stopDrag = null
    }
    const drop = (ev: PointerEvent): void => {
      if (ev.pointerId === e.pointerId) stop()
    }
    stopDrag?.()
    stopDrag = stop
    window.addEventListener('pointermove', follow)
    window.addEventListener('pointerup', drop)
    window.addEventListener('pointercancel', drop)
  }
  onDestroy(() => stopDrag?.())

  // A first press on the title takes the dialog, so it must not start selecting text or take the
  // focus from a field; a second or third is a double or triple click, which selects as anywhere.
  function onPress(e: MouseEvent): void {
    if (e.button !== 0 || e.shiftKey || !onTitle(e)) return
    if (e.detail > 1) stopDrag?.()
    else e.preventDefault()
  }

  /** Kept whole on the screen when the app's window or the dialog's own content changes size. */
  function keep(): void {
    if (!place || !scrim || !frame) return
    if (narrow()) {
      place = null
      return
    }
    // Only a `window` carries its size in its place; the others size themselves.
    const { width: w, height: h } = frame.getBoundingClientRect()
    const now = shape === 'window' ? place : { ...place, w, h }
    const next = keptInside(now, scrim.getBoundingClientRect())
    if (next.x !== place.x || next.y !== place.y || next.w !== place.w || next.h !== place.h) place = next
  }

  $effect(() => {
    if (!frame || shape === 'side') return
    const seen = new ResizeObserver(keep)
    seen.observe(frame)
    return () => seen.disconnect()
  })

  function onWindowKey(e: KeyboardEvent): void {
    // A field that uses Esc itself (a rename) calls preventDefault, and the dialog stays.
    if (e.key !== 'Escape' || e.defaultPrevented || !isFront(id) || locked) return
    e.preventDefault()
    if (onEscape) onEscape()
    else onClose()
  }

  function onFrameKey(e: KeyboardEvent): void {
    if (e.key !== 'Tab' || !frame) return
    const focusable = Array.from(frame.querySelectorAll<HTMLElement>(FOCUSABLE))
    const to = wrapTab(focusable, document.activeElement, e.shiftKey, frame)
    if (to) {
      e.preventDefault()
      to.focus()
    }
  }
</script>

<svelte:window onkeydown={onWindowKey} onresize={keep} />

<div
  class="scrim"
  bind:this={scrim}
  style:z-index={layer}
  onclick={() => !locked && onClose()}
  role="presentation"
  in:fade={{ duration }}
></div>

<div
  class="frame {shape}"
  class:top
  class:scroll
  class:movable={shape !== 'side'}
  class:placed={place !== null}
  style:left={place ? `${place.x}px` : null}
  style:top={place ? `${place.y}px` : null}
  style:width={place && shape === 'window' ? `${place.w}px` : null}
  style:height={place && shape === 'window' ? `${place.h}px` : null}
  style:z-index={layer + 1}
  style:--w={width}
  style:--h={height}
  style:--pad={padding}
  style:--gap={gap}
  {role}
  aria-modal="true"
  aria-label={label}
  aria-labelledby={labelledby}
  aria-describedby={describedby}
  tabindex="-1"
  bind:this={frame}
  onkeydown={onFrameKey}
  onpointerdown={(e) => grab(e, null)}
  onmousedown={onPress}
  in:enter
>
  {#if shape === 'window'}
    <header class="strip" role="presentation" ondblclick={() => (place = null)}>
      <h2>{label}</h2>
      <button class="strip-close" type="button" onclick={onClose} aria-label="Close {label}" use:tooltip={`Close ${label} (Esc)`}>
        <Icon name="x" size={16} />
      </button>
    </header>
  {/if}
  {@render children()}
  {#if shape === 'window'}
    {#each GRIPS as grip (grip)}
      <div class="grip grip-{grip}" aria-hidden="true" onpointerdown={(e) => grab(e, grip)}></div>
    {/each}
  {/if}
</div>

{#if edge}
  <div class="edge" style:z-index={layer + 2}>{@render edge()}</div>
{/if}

<style>
  .scrim {
    position: fixed;
    inset: 0;
    background: var(--scrim);
  }
  .frame {
    position: fixed;
    display: flex;
    flex-direction: column;
    gap: var(--gap, 0);
    color: var(--fg);
    outline: none; /* focused when nothing inside asks for it, so Tab and Esc act here */
  }
  /* Centred without a transform: a transform would make every `position: fixed` inside the
     frame (a menu, a tooltip anchor) measure from the frame instead of the window. */
  .card {
    inset: 0;
    margin: auto;
    width: min(94vw, var(--w));
    height: fit-content;
    max-height: var(--h, 90vh);
    overflow: auto;
    gap: var(--gap, var(--space-2));
    padding: var(--pad, var(--space-4));
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow-2);
  }
  .card.top {
    top: 12vh;
    bottom: auto;
  }
  .side {
    top: 0;
    right: 0;
    bottom: 0;
    width: var(--w);
    max-width: 96vw;
    padding: var(--pad, 0 1.2rem 1.2rem);
    overflow: hidden;
    background: var(--bg);
    border-left: 1px solid var(--border);
    box-shadow: var(--shadow-2);
  }
  .side.scroll {
    overflow-y: auto;
  }
  .screen {
    inset: 0;
    margin: auto;
    width: min(var(--w), calc(100vw - 2rem));
    height: min(var(--h, 52rem), calc(100vh - 2rem));
    padding: var(--pad, 0);
    overflow: hidden;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-2);
  }
  .window {
    inset: var(--topbar-h, 0px) 0 0;
    margin: auto;
    width: min(var(--w), calc(100vw - 2rem));
    height: min(var(--h, 47.5rem), calc(100vh - var(--topbar-h, 0px) - 2rem));
    overflow: hidden;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow-2);
  }
  .frame.placed {
    right: auto;
    bottom: auto;
    margin: 0;
  }
  @media not all and (max-width: 720px) {
    .movable > :global(:first-child) {
      cursor: move;
      touch-action: none;
    }
  }
  .strip {
    flex: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
    padding: 0.55rem 0.6rem 0.55rem 1.1rem;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    user-select: none;
  }
  .strip h2 {
    margin: 0;
    font-size: var(--text-lg);
    font-weight: 600;
  }
  .strip-close {
    display: inline-flex;
    padding: 0.35rem;
    border: none;
    border-radius: 6px;
    background: none;
    color: var(--fg-2);
    cursor: pointer;
  }
  .strip-close:hover {
    background: var(--surface-2);
    color: var(--fg);
  }
  /* Thin bands along the edges and squares at the corners; only the lower right one is drawn. */
  .grip {
    position: absolute;
    touch-action: none;
  }
  .grip-n,
  .grip-s {
    left: 12px;
    right: 12px;
    height: 6px;
    cursor: ns-resize;
  }
  .grip-e,
  .grip-w {
    top: 12px;
    bottom: 12px;
    width: 6px;
    cursor: ew-resize;
  }
  .grip-ne,
  .grip-nw,
  .grip-se,
  .grip-sw {
    width: 14px;
    height: 14px;
  }
  .grip-ne,
  .grip-sw {
    cursor: nesw-resize;
  }
  .grip-nw,
  .grip-se {
    cursor: nwse-resize;
  }
  .grip-n,
  .grip-ne,
  .grip-nw {
    top: 0;
  }
  .grip-s,
  .grip-se,
  .grip-sw {
    bottom: 0;
  }
  .grip-e,
  .grip-ne,
  .grip-se {
    right: 0;
  }
  .grip-w,
  .grip-nw,
  .grip-sw {
    left: 0;
  }
  .grip-se {
    background: linear-gradient(
      135deg,
      transparent 58%,
      var(--fg-2) 58% 64%,
      transparent 64% 74%,
      var(--fg-2) 74% 80%,
      transparent 80%
    );
    opacity: 0.6;
  }
  /* The layer above the frame takes no clicks itself; what it draws does. */
  .edge {
    position: fixed;
    inset: 0;
    pointer-events: none;
  }
  .edge > :global(*) {
    pointer-events: auto;
  }
  @media (max-width: 640px) {
    .card {
      width: 94vw;
      max-height: 90vh;
    }
    /* It starts 12vh down: at 90vh the end of a long list was under the window's edge. */
    .card.top {
      max-height: 84vh;
    }
  }
</style>
