// The size of the app's text (Settings > General): three sizes, remembered in this window's storage.
//
// Every size in the app is in rem, so one value on <html> scales all of it: `data-text` picks it, and
// app.css holds what each one is. Like the theme, public/boot.js puts it on the page before anything
// is drawn, by the same key and values (src/boot.test.ts holds the two together).

export type TextSize = 'default' | 'medium' | 'large'

const STORAGE_KEY = 'textSize'

export function getTextSize(): TextSize {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    return stored === 'medium' || stored === 'large' ? stored : 'default'
  } catch {
    return 'default'
  }
}

export function setTextSize(size: TextSize): void {
  try {
    localStorage.setItem(STORAGE_KEY, size)
  } catch {
    // No storage: the size holds until the window closes.
  }
}

export function applyTextSize(size: TextSize): void {
  if (size === 'default') delete document.documentElement.dataset.text
  else document.documentElement.dataset.text = size
}
