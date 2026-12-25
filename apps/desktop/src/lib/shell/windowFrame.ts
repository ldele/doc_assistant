// Where a moved dialog sits and how a drag changes it (shell/Dialog.svelte: a card, a screen and a
// window move by their title row; only a window is resized).
//
// Pure geometry in CSS pixels, so `node --test` reaches it: the frame reads the pointer and the
// room it may use, and asks here for the next place. Two rules hold throughout: the window stays
// inside its room, and it never gets smaller than it can be read at, unless the room itself is.

export interface Place {
  x: number
  y: number
  w: number
  h: number
}

/** The area a window may use: the app's window under its top bar. */
export interface Room {
  left: number
  top: number
  right: number
  bottom: number
}

/** An edge or a corner, by compass point. */
export const GRIPS = ['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw'] as const
export type Grip = (typeof GRIPS)[number]

export const MIN_WIDTH = 640
export const MIN_HEIGHT = 480

/** Under this the dialog already takes the window's width, so there is nowhere to move it. The same
 *  width as the app's narrow layout. */
export const NARROW = '(max-width: 720px)'

/** A press that moves less than this is a click, not a drag. */
const SHAKE = 3

export function isDrag(dx: number, dy: number): boolean {
  return Math.hypot(dx, dy) >= SHAKE
}

/** Whether a press at `x`, `y` is on the title row: from the dialog's own top edge down to the foot
 *  of its first line (`rowBottom`), leaving out its scrollbar. `inner` is its width without one. */
export function onTitleRow(x: number, y: number, frame: Room, inner: number, rowBottom: number): boolean {
  return x >= frame.left && x <= frame.left + inner && y >= frame.top && y <= Math.min(rowBottom, frame.bottom)
}

/** `v` between `lo` and `hi`; `lo` when the two have crossed (a room smaller than the window). */
function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(v, hi))
}

/** The window moved by a drag of its title strip, from where the drag began. */
export function moved(from: Place, room: Room, dx: number, dy: number): Place {
  return {
    ...from,
    x: clamp(from.x + dx, room.left, room.right - from.w),
    y: clamp(from.y + dy, room.top, room.bottom - from.h),
  }
}

/** The window resized by a drag of one grip. The opposite edge stays where it was. */
export function resized(from: Place, room: Room, grip: Grip, dx: number, dy: number): Place {
  const minW = Math.min(MIN_WIDTH, room.right - room.left)
  const minH = Math.min(MIN_HEIGHT, room.bottom - room.top)
  let { x, y, w, h } = from
  if (grip.includes('e')) w = clamp(from.w + dx, minW, room.right - from.x)
  if (grip.includes('s')) h = clamp(from.h + dy, minH, room.bottom - from.y)
  if (grip.includes('w')) {
    const right = from.x + from.w
    w = clamp(from.w - dx, minW, right - room.left)
    x = right - w
  }
  if (grip.includes('n')) {
    const bottom = from.y + from.h
    h = clamp(from.h - dy, minH, bottom - room.top)
    y = bottom - h
  }
  return { x, y, w, h }
}

/** The window after the app's own window changed size: shrunk to fit, then moved back inside. */
export function keptInside(place: Place, room: Room): Place {
  const w = Math.min(place.w, room.right - room.left)
  const h = Math.min(place.h, room.bottom - room.top)
  return moved({ ...place, w, h }, room, 0, 0)
}
