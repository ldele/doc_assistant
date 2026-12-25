// Runs in <head>, before anything is drawn: puts the theme chosen in Settings on the page, so the
// start screen has it too (boot.css). The same key and rule as src/lib/core/theme.ts, which
// src/boot.test.ts holds them to. A file, not inline: the window's CSP admits only its own files.
try {
  const theme = localStorage.getItem('theme')
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme
} catch {
  // No storage: the start screen follows the system.
}
