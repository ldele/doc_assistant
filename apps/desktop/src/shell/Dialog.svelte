<script lang="ts">
  // The one dialog frame (ADR-063 choice 8): the backdrop, the frame, *Esc*, where focus starts,
  // *Tab* kept inside, and focus handed back on close. Every dialog in the app is one of these;
  // what it shows is its own (`children`). Until 2026-11-06 twenty components drew all of this
  // for themselves, with four looks of backdrop and an *Esc* guard per question they could open.
  //
  // Four shapes: a `card` centred on the screen (most dialogs), a `side` panel along the right
  // edge (a source), a `screen` that takes most of the window (Indexing), and a `window` with a
  // title strip that moves it and edges that resize it (Settings). The list of open dialogs
  // (lib/shell/dialogs.ts) decides which one *Esc* closes and puts a dialog opened from another
  // above it.
  //
  // A `window` opens in the middle, under the top bar, which on Windows is the app's own title bar.
  // Its backdrop covers the bar, window controls included, as every dialog's does (ADR-065 choice 6,
  // kept by the user on 2026-12-21: until then this one shape left the bar usable, interface review
  // item 9). Its strip carries `label` and the close button; a double-click on the strip
  // puts it back in the middle at its first size. Where it may go is lib/shell/windowFrame.ts.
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
  import { GRIPS, keptInside, moved, resized, type Grip, type Place } from '../lib/shell/windowFrame'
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

  // A `window`: where it was moved or resized to, or null for the middle at its first size.
  let place = $state<Place | null>(null)
  let scrim = $state<HTMLDivElement | null>(null)

  function grab(e: PointerEvent, grip: Grip | null): void {
    if (e.button !== 0 || !frame || !scrim || (e.target as Element).closest('button')) return
    e.preventDefault()
    const { x, y, width: w, height: h } = frame.getBoundingClientRect()
    const from: Place = { x, y, w, h }
    const room = scrim.getBoundingClientRect()
    const startX = e.clientX
    const startY = e.clientY
    const handle = e.currentTarget as HTMLElement
    handle.setPointerCapture(e.pointerId)
    const follow = (ev: PointerEvent): void => {
      const dx = ev.clientX - startX
      const dy = ev.clientY - startY
      place = grip ? resized(from, room, grip, dx, dy) : moved(from, room, dx, dy)
    }
    const drop = (): void => {
      handle.removeEventListener('pointermove', follow)
      handle.removeEventListener('pointerup', drop)
      handle.removeEventListener('pointercancel', drop)
    }
    handle.addEventListener('pointermove', follow)
    handle.addEventListener('pointerup', drop)
    handle.addEventListener('pointercancel', drop)
  }

  function onAppResize(): void {
    if (place && scrim) place = keptInside(place, scrim.getBoundingClientRect())
  }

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

<svelte:window onkeydown={onWindowKey} onresize={onAppResize} />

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
  class:placed={place !== null}
  style:left={place ? `${place.x}px` : null}
  style:top={place ? `${place.y}px` : null}
  style:width={place ? `${place.w}px` : null}
  style:height={place ? `${place.h}px` : null}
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
  in:enter
>
  {#if shape === 'window'}
    <!-- Moving it is a pointer's convenience: it opens in the middle, whole and usable, so no key
         has to move it. -->
    <header class="strip" role="presentation" onpointerdown={(e) => grab(e, null)} ondblclick={() => (place = null)}>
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
    box-shadow: var(--shadow-side);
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
  .window.placed {
    inset: auto;
    margin: 0;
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
    cursor: move;
    user-select: none;
    touch-action: none;
  }
  .strip h2 {
    margin: 0;
    font-size: 1.05rem;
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
  }
</style>
