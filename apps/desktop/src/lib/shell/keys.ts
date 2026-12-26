// The app's own keys (interface review item 10): which press means which job, and when a press is
// left alone. Pure, so `keys.test.ts` pins it; App.svelte's window handler runs the action.
//
// A key never fires while the user is typing (an input, a text area, an editable region) unless it
// carries Ctrl/⌘, and never while a window or a menu is open: Esc belongs to that window first, and
// a tab change under a dialog would move the screen behind it.

export type KeyAction =
  | 'search'
  | 'settings'
  | 'find'
  | 'tab-chat'
  | 'tab-library'
  | 'tab-graph'
  | 'new-chat'
  | 'back'
  | 'forward'
  | 'leave-document'
  | 'close-sidebar'
  | 'zoom-in'
  | 'zoom-out'
  | 'zoom-reset'

export interface KeyPress {
  key: string
  /** The physical key: on a keyboard whose top row types accents, `0` is only a `code`. */
  code: string
  ctrlKey: boolean
  metaKey: boolean
  altKey: boolean
  shiftKey: boolean
}

export interface KeyContext {
  /** Focus is in a field that takes text. */
  typing: boolean
  /** A dialog, window or menu is open. */
  overlay: boolean
  /** The Library is on screen: its search box is what Ctrl/⌘ F goes to. */
  onLibrary: boolean
  /** A document's page is on screen. */
  onDocument: boolean
  /** On a narrow window, the sidebar is open over the screen. */
  sidebarOver: boolean
}

/** The job a press asks for, or null when it is not one of the app's keys or is not for now. */
export function keyAction(e: KeyPress, ctx: KeyContext): KeyAction | null {
  const mod = (e.ctrlKey || e.metaKey) && !e.altKey
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key
  // Search and Settings toggle their own overlay, so they answer even with it open.
  if (mod && !e.shiftKey && k === 'k') return 'search'
  if (mod && !e.shiftKey && k === ',') return 'settings'
  // So does the zoom: a dialog too small to read is when it is wanted.
  if (mod && (k === '+' || (k === '=' && !e.shiftKey))) return 'zoom-in'
  if (mod && !e.shiftKey && k === '-') return 'zoom-out'
  if (mod && !e.shiftKey && (k === '0' || e.code === 'Digit0')) return 'zoom-reset'
  if (ctx.overlay) return null
  if (mod && !e.shiftKey) {
    if (k === '1') return 'tab-chat'
    if (k === '2') return 'tab-library'
    if (k === '3') return 'tab-graph'
    if (k === 'n') return 'new-chat'
    if (k === 'f' && ctx.onLibrary) return 'find'
    return null
  }
  // It covers the screen, so Esc puts it away first, from its own filter box too.
  if (k === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey && ctx.sidebarOver) return 'close-sidebar'
  if (ctx.typing) return null
  if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
    if (k === 'ArrowLeft') return 'back'
    if (k === 'ArrowRight') return 'forward'
    return null
  }
  if (k === 'Escape' && !e.ctrlKey && !e.metaKey && !e.altKey && ctx.onDocument) return 'leave-document'
  return null
}

/** Whether a key held down does its job again and again. Only walking the history does: Ctrl/⌘ K held
 *  a moment too long opened and closed the search in turn (ROADMAP 74). */
export function repeatsWhenHeld(action: KeyAction): boolean {
  return action === 'back' || action === 'forward'
}

/** The name of the key the app's shortcuts are held with, as this computer's keyboard prints it. */
export const MOD_KEY =
  typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform ?? '') ? '⌘' : 'Ctrl'

/** Whether `el` takes typed text, so a bare key there is the user's, not the app's. */
export function takesText(el: Element | null): boolean {
  if (!el) return false
  const tag = el.tagName
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true
  if (tag === 'INPUT') {
    const type = (el.getAttribute('type') ?? 'text').toLowerCase()
    return !['button', 'checkbox', 'radio', 'range', 'submit', 'reset', 'color', 'file'].includes(type)
  }
  return (el as HTMLElement).isContentEditable === true
}
