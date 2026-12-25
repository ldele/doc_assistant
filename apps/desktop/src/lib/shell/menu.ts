// Keys for a dropdown menu (`role="menu"`), as a Svelte action (interface review item 10). On open
// the first item takes the focus; Up/Down/Home/End move between items; Tab and Esc close it (three
// of the six menus had no Esc of their own). When the menu goes away the focus returns to what
// opened it, unless something else took it (a dialog a menu item opened).
import type { Action } from 'svelte/action'

import { gridStep } from '../library/virtual'

function items(node: HTMLElement): HTMLElement[] {
  return [...node.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"], [role="menuitemcheckbox"]')].filter(
    (el) => !(el as HTMLButtonElement).disabled,
  )
}

export const menuKeys: Action<HTMLElement, () => void> = (node, close) => {
  let onClose = close
  const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
  const first = items(node)[0]
  first?.focus()

  function onKey(e: KeyboardEvent): void {
    // Tab and Esc close it, and the focus goes back to its button (on destroy, below).
    if (e.key === 'Tab' || e.key === 'Escape') {
      e.preventDefault()
      onClose?.()
      return
    }
    const list = items(node)
    const at = list.indexOf(document.activeElement as HTMLElement)
    const to = gridStep(at < 0 ? 0 : at, list.length, 1, e.key)
    if (to === null) {
      // Down from outside the items lands on the first.
      if (at < 0 && (e.key === 'ArrowDown' || e.key === 'ArrowUp') && list.length > 0) {
        e.preventDefault()
        list[0].focus()
      }
      return
    }
    e.preventDefault()
    list[to].focus()
  }
  node.addEventListener('keydown', onKey)
  return {
    update(next) {
      onClose = next
    },
    destroy() {
      node.removeEventListener('keydown', onKey)
      const now = document.activeElement
      const lost = now === null || now === document.body || node.contains(now)
      if (lost && opener?.isConnected) opener.focus()
    },
  }
}
