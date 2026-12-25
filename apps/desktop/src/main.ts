import { mount } from 'svelte'
import './lib/core/fonts.css'
import './app.css'
import './shared.css'
import Root from './Root.svelte'
import { applyTheme, getTheme } from './lib/core/theme'

// public/boot.js has set the theme for the start screen already; from here theme.ts owns it.
applyTheme(getTheme())

const target = document.getElementById('app')
if (!target) throw new Error('#app mount point missing')
// index.html draws a start screen inside #app before any script runs; mount() appends, so clear it.
target.replaceChildren()

export default mount(Root, { target })
