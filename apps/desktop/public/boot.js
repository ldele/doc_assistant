// Runs in <head>, before anything is drawn: puts the theme and the text size chosen in Settings on
// the page, so the start screen has them too (boot.css). The same keys and rules as theme.ts and
// textsize.ts in src/lib/core, which src/boot.test.ts holds them to. A file, not inline: the window's CSP admits only its own files.
try {
  const theme = localStorage.getItem('theme')
  if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme
  const text = localStorage.getItem('textSize')
  if (text === 'medium' || text === 'large') document.documentElement.dataset.text = text
} catch {
  // No storage: the start screen follows the system, at the default size.
}

// Until the app is on the page, an error in its own files (one missing, one that fails as it runs)
// says what failed in place of the start screen, which would otherwise stay for good (KI-99). From
// then on the app's own boundary does it (src/Root.svelte). Built as text, never as HTML.
if (typeof addEventListener === 'function') {
  addEventListener(
    'error',
    (event) => {
      const app = document.getElementById('app')
      if (!app || (app.firstElementChild && !app.querySelector('.boot'))) return
      const file = event.target && event.target.tagName === 'SCRIPT' && event.target.src
      const what = event.message || (file ? 'a file of the app could not be loaded: ' + file : '')
      if (!what) return
      const box = document.createElement('div')
      box.className = 'boot'
      box.setAttribute('role', 'alert')
      const line = (text) => {
        const p = document.createElement('p')
        p.textContent = text
        box.append(p)
      }
      line('Provenote’s window could not start. Your library is not affected.')
      line(what)
      const again = document.createElement('button')
      again.type = 'button'
      again.textContent = 'Load again'
      again.addEventListener('click', () => location.reload())
      box.append(again)
      app.replaceChildren(box)
    },
    true, // a file that does not load raises its error on its own tag, which never bubbles
  )
}
