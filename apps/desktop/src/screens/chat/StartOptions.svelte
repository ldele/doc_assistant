<script lang="ts">
  // A new chat's options, on one line on the question box (interface review item 11,
  // docs/wireframes/start-screen.md `[s2]`): the mode chips, *Search in* with the folder list, and
  // *Make this my default*. They show only until the first question, which stores the choice for
  // the chat; the chat line at the top names it after that (A8a, W1). The composer itself still
  // holds the text box and *Send* only: this line sits above it, outside the `<footer>`.
  import Icon from '../../shell/Icon.svelte'
  import FolderTicks from './FolderTicks.svelte'
  import type { ChatMode, LibraryFolder } from '../../lib/core/types'
  import { previewScope } from '../../lib/core/api'
  import { searchInLabel, type FolderChoice } from '../../lib/chat/setup'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    modes,
    folders,
    libraryCount,
    modeId = $bindable(),
    choice = $bindable(),
    notice,
    savedNote,
    onMakeDefault,
  }: {
    modes: ChatMode[]
    folders: LibraryFolder[]
    libraryCount: number
    modeId: string
    choice: FolderChoice
    /** What the defaults could not keep (a folder or mode that no longer exists), or ''. */
    notice: string
    /** Said once *Make this my default* has saved, or ''. */
    savedNote: string
    onMakeDefault: () => void
  } = $props()

  const mode = $derived(modes.find((m) => m.id === modeId) ?? null)
  let union = $state<number | null>(null)
  let open = $state(false)

  // *Search in*'s count, asked of the backend whenever the choice changes, open or closed.
  let asked = 0
  $effect(() => {
    const ids = choice === null ? null : [...choice]
    const n = ++asked
    union = null
    if (ids === null) return
    previewScope(ids)
      .then((s) => {
        if (n === asked) union = s?.doc_count ?? 0
      })
      .catch(() => {
        if (n === asked) union = null
      })
  })
  let wrapEl = $state<HTMLElement | null>(null)

  $effect(() => {
    if (!open) return
    function onDown(e: PointerEvent): void {
      if (wrapEl && !wrapEl.contains(e.target as Node)) open = false
    }
    function onKey(e: KeyboardEvent): void {
      if (e.key === 'Escape') open = false
    }
    window.addEventListener('pointerdown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('pointerdown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  })
</script>

<div class="startopts">
  <div class="row">
    <div class="modechips" role="group" aria-label="Chat mode">
      {#each modes as m (m.id)}
        <button
          class="modechip"
          class:on={m.id === modeId}
          aria-pressed={m.id === modeId}
          onclick={() => (modeId = m.id)}
          type="button"
          use:tooltip={m.built_in
            ? `Answer as ${m.name}. Your first question fixes it for this chat; to change it later, continue in a new chat`
            : `Answer as ${m.name}, your own mode; its answers are marked not evaluated. Your first question fixes it for this chat`}
        >{m.name}</button>
      {/each}
    </div>

    <div class="searchin" bind:this={wrapEl}>
      <span class="label muted">Search in</span>
      <button
        class="scopebtn"
        class:scoped={choice !== null}
        aria-haspopup="dialog"
        aria-expanded={open}
        onclick={() => (open = !open)}
        type="button"
        use:tooltip={'Choose which documents this chat searches: the whole library or some folders. Your first question fixes it for this chat'}
      >
        <Icon name="folder" size={13} />
        <span class="scopetext">{searchInLabel(choice, folders, libraryCount, union)}</span>
        <Icon name="chevron-down" size={13} />
      </button>
      {#if open}
        <!-- Opens upward: the line sits on the question box at the bottom of the pane. -->
        <div class="pop" role="dialog" aria-label="Search in">
          <FolderTicks {folders} {libraryCount} bind:choice {union} preview={false} name="start" />
        </div>
      {/if}
    </div>

    <button class="btn btn-quiet makedefault" onclick={onMakeDefault} type="button" use:tooltip={'Start every New chat with this mode and these folders; the ⚙ beside New chat changes it later'}>
      Make this my default
    </button>
  </div>
  {#if mode && !mode.built_in}
    <p class="note muted">{mode.name} is yours: its answers are marked not evaluated.</p>
  {/if}
  {#if notice}
    <p class="note warn">{notice}</p>
  {/if}
  {#if savedNote}<p class="note muted" role="status">{savedNote}</p>{/if}
</div>

<style>
  .startopts {
    padding-top: var(--space-2);
    border-top: 1px solid var(--border);
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }
  .modechips {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-1);
  }
  .modechip {
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    color: var(--fg);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0 var(--space-2);
    min-height: 28px;
  }
  .modechip:hover {
    border-color: var(--accent);
  }
  /* The chosen mode, in both themes: the accent's tint, never a fixed colour. */
  .modechip.on {
    color: var(--accent);
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 12%, var(--surface));
    font-weight: 600;
  }
  .searchin {
    position: relative;
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-width: 0;
  }
  .label {
    font-size: 0.78rem;
    white-space: nowrap;
  }
  .scopebtn {
    font: inherit;
    font-size: var(--text-sm);
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    min-height: 28px;
    max-width: 18rem;
    cursor: pointer;
    color: var(--fg);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0 0.6rem;
  }
  .scopetext {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .scopebtn.scoped {
    color: var(--accent);
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, var(--surface));
  }
  .pop {
    position: absolute;
    bottom: calc(100% + 4px);
    left: 0;
    z-index: 30;
    width: 18rem;
    max-height: 60vh;
    overflow-y: auto;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-2);
    padding: var(--space-3);
  }
  /* The same size as the rest of the line, so all of it fits on one at 1024 × 768. */
  .makedefault {
    margin-left: auto;
    font-size: var(--text-sm);
  }
  .note {
    margin: var(--space-1) 0 0;
    font-size: 0.74rem;
  }
  .note.warn {
    color: var(--warn-fg);
  }
</style>
