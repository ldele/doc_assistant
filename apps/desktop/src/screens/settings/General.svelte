<script lang="ts">
  // Settings > General: the theme, the text size, and every conversation exported to one Markdown
  // file. The window holds the export's state, which it keeps while another page shows. In the
  // installed app, also the engine's log (KI-90).
  import { exportAllConversations } from '../../lib/core/api'
  import { shell } from '../../lib/shell/shell.svelte'
  import { isTauri, openLogFolder } from '../../lib/core/tauri'
  import { getTheme, setTheme, applyTheme, type Theme } from '../../lib/core/theme'
  import { getTextSize, setTextSize, applyTextSize, type TextSize } from '../../lib/core/textsize'
  import { MOD_KEY } from '../../lib/shell/keys'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    exporting = $bindable(),
    exportError = $bindable(),
  }: {
    exporting: boolean
    exportError: string | null
  } = $props()

  const THEMES: { id: Theme; label: string; hint: string }[] = [
    { id: 'system', label: 'System', hint: 'Follow this computer’s light or dark setting' },
    { id: 'light', label: 'Light', hint: 'Always use the light theme' },
    { id: 'dark', label: 'Dark', hint: 'Always use the dark theme' },
  ]

  const TEXT_SIZES: { id: TextSize; label: string; hint: string }[] = [
    { id: 'default', label: 'Default', hint: 'Show the app at its own size' },
    { id: 'medium', label: 'Medium', hint: 'Make all text a little larger' },
    { id: 'large', label: 'Large', hint: 'Make all text a quarter larger' },
  ]

  let theme = $state<Theme>(getTheme())
  let logError = $state<string | null>(null)
  let textSize = $state<TextSize>(getTextSize())

  // The theme needs no engine; the conversations are in the library (KI-106). Only while it
  // *opens*: once it was open, the button stays pressable and a failure is shown.
  const opening = $derived(shell.status === 'connecting')

  function onThemeChange(t: Theme): void {
    theme = t
    setTheme(t)
    applyTheme(t)
  }

  async function openLog(): Promise<void> {
    logError = null
    try {
      await openLogFolder()
    } catch (e) {
      logError = `The log folder did not open: ${e instanceof Error ? e.message : String(e)}`
    }
  }

  function onTextSizeChange(s: TextSize): void {
    textSize = s
    setTextSize(s)
    applyTextSize(s)
  }

  // A failure is shown, not swallowed: the whole point of the button is to be trusted before a
  // delete, so a silent no-op would be the worst outcome it could have.
  async function exportHistory(): Promise<void> {
    exporting = true
    exportError = null
    try {
      await exportAllConversations()
    } catch (e) {
      exportError = `Export failed: ${e instanceof Error ? e.message : String(e)}`
    } finally {
      exporting = false
    }
  }
</script>

<h4 class="set-head">Display</h4>
<div class="set-box">
  <div class="set-row" data-set="theme">
    <div class="set-what"><span class="set-name">Theme</span></div>
    <div class="set-choice" role="radiogroup" aria-label="Theme">
      {#each THEMES as t (t.id)}
        <button
          type="button"
          role="radio"
          aria-checked={theme === t.id}
          onclick={() => onThemeChange(t.id)}
          use:tooltip={t.hint}
        >
          {t.label}
        </button>
      {/each}
    </div>
  </div>
  <div class="set-row" data-set="text-size">
    <div class="set-what">
      <span class="set-name">Text size</span>
      <p class="set-hint">
        To make everything larger, pictures too, press {MOD_KEY} and + (- for smaller, 0 to go back).
      </p>
    </div>
    <div class="set-choice" role="radiogroup" aria-label="Text size">
      {#each TEXT_SIZES as s (s.id)}
        <button
          type="button"
          role="radio"
          aria-checked={textSize === s.id}
          onclick={() => onTextSizeChange(s.id)}
          use:tooltip={s.hint}
        >
          {s.label}
        </button>
      {/each}
    </div>
  </div>
</div>

<!-- Export lives here rather than next to the sidebar's delete because it is a whole-history
     action, and because the order matters: the file is the copy you can act on, the soft delete
     is not (user request 2026-08-10). -->
<h4 class="set-head">Chat history</h4>
<div class="set-box">
  <div class="set-row" data-set="history">
    <div class="set-what">
      <span class="set-name">Export all conversations</span>
      <p class="set-hint">
        Every conversation in one Markdown file, with no cap, unlike the sidebar list. Delete chats
        from the sidebar’s select mode (✓).
      </p>
      {#if exportError}<p class="set-err" role="alert">{exportError}</p>{/if}
    </div>
    <button
      class="btn"
      onclick={exportHistory}
      disabled={exporting || opening}
      type="button"
      use:tooltip={opening ? 'Waits for your library, which is still opening' : 'Save every conversation to one file'}
    >
      {exporting ? 'Exporting…' : 'Export'}
    </button>
  </div>
</div>

{#if isTauri()}
  <h4 class="set-head">Problems</h4>
  <div class="set-box">
    <div class="set-row" data-set="log">
      <div class="set-what">
        <span class="set-name">Log</span>
        <p class="set-hint">
          What the engine did in this launch and the one before, for reporting a problem. It names
          your files and folders, so read it before you share it. The app never sends it.
        </p>
        {#if logError}<p class="set-err" role="alert">{logError}</p>{/if}
      </div>
      <button class="btn" type="button" onclick={openLog} use:tooltip={"Show the engine's log in the file manager"}>
        Open the log folder
      </button>
    </div>
  </div>
{/if}
