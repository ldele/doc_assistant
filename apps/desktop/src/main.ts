import { mount } from 'svelte'
import './lib/core/fonts.css'
import './app.css'
import './shared.css'
import Root from './Root.svelte'
import { applyTextSize, getTextSize } from './lib/core/textsize'
import { applyTheme, getTheme } from './lib/core/theme'
import { restoreZoom } from './lib/shell/zoom.svelte'

// public/boot.js has set the theme and the text size for the start screen already; from here
// theme.ts and textsize.ts own them.
applyTheme(getTheme())
applyTextSize(getTextSize())
restoreZoom()

const target = document.getElementById('app')
if (!target) throw new Error('#app mount point missing')
// index.html draws a start screen inside #app before any script runs; mount() appends, so clear it.
target.replaceChildren()

export default mount(Root, { target })
