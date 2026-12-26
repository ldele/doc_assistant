<script lang="ts">
  // Unified top toolbar (browser-chrome shell): one bar across the whole window carrying the app
  // menu, settings, sidebar toggle, search, back/forward, the mode tabs, the brand and (Windows)
  // the window controls — the pattern replaces the old split of mode-pills-in-sidebar +
  // actions-in-header.
  //
  // Reads shell chrome state (`shell`, `sidebarPrefs`) straight from its leaf rune modules rather
  // than through props — that is the point of step 5 phase 1. Props are only the things App
  // genuinely owns: the nav-history cursor and the callbacks that orchestrate other domains.
  import Icon from './Icon.svelte'
  import { shell, type Mode } from '../lib/shell/shell.svelte'
  import { sidebarPrefs, toggleSidebarCollapsed } from '../lib/shell/prefs.svelte'
  import { GRAPH_TAB_ENABLED } from '../lib/core/features'
  import { canAccept, openChooser, unavailableReason } from '../lib/library/accept.svelte'
  import appMark from '../assets/brand/app-mark.png'
  import WindowControls from './WindowControls.svelte'
  import { tooltip } from '../lib/shell/tooltip'
  import { menuKeys } from '../lib/shell/menu'

  interface Props {
    canBack: boolean
    canForward: boolean
    onNavBack: () => void
    onNavForward: () => void
    /** App owns mode switching — it lazy-loads each mode's data (four domains). */
    onSelectMode: (m: Mode) => void
    onOpenSearch: () => void
    /** Export is chat-only and needs live turn state, so App decides when it is available. */
    exportDisabled: boolean
    onExport: () => void
  }
  const {
    canBack,
    canForward,
    onNavBack,
    onNavForward,
    onSelectMode,
    onOpenSearch,
    exportDisabled,
    onExport,
  }: Props = $props()

  // The bar's height, for what opens under it: a movable window opens below the bar, which its
  // backdrop still covers (shell/Dialog.svelte, shape `window`).
  let height = $state(0)
  $effect(() => {
    document.documentElement.style.setProperty('--topbar-h', `${height}px`)
  })
</script>

<!-- The top bar is the window's title bar on Windows (ADR-065): its empty space drags the window and
     a double-click maximises or restores it ("deep": anywhere in the bar; buttons and tabs never drag).
     The two sides take equal room, so the tabs sit in the middle of the window until a side needs more. -->
<div class="topbar" data-tauri-drag-region="deep" bind:offsetHeight={height}>
  <div class="tb-side">
  <div class="tb-cluster">
    <!-- Never a drag region: the open menu's backdrop covers the window, and a press on it closes the menu. -->
    <div class="menuwrap" data-tauri-drag-region="false">
      <button
        class="tb-btn"
        class:on={shell.appMenuOpen}
        onclick={() => (shell.appMenuOpen = !shell.appMenuOpen)}
        aria-label="Menu"
        aria-haspopup="menu"
        aria-expanded={shell.appMenuOpen}
        use:tooltip={'Open the app menu'}
        type="button"><Icon name="menu" size={17} /></button
      >
      {#if shell.appMenuOpen}
        <div class="menu-backdrop" onclick={() => (shell.appMenuOpen = false)} role="presentation"></div>
        <div class="appmenu" role="menu" use:menuKeys={() => (shell.appMenuOpen = false)}>
          <!-- The add-documents action lives in the Library header row (2026-08-24), where it sits
               with the other document actions. This entry is what keeps it reachable from Chat —
               without it, moving the button out of the toolbar would cost that reach entirely. -->
          <button
            class="appmenuitem"
            role="menuitem"
            onclick={() => { shell.appMenuOpen = false; openChooser() }}
            disabled={!canAccept()}
            use:tooltip={unavailableReason() ?? 'Choose files or a folder to add to your library'}
            type="button"
          >
            <Icon name="plus" size={15} /> Add documents…
          </button>
          <button
            class="appmenuitem"
            role="menuitem"
            disabled={shell.mode !== 'chat' || exportDisabled}
            onclick={() => { shell.appMenuOpen = false; onExport() }}
            type="button"
            use:tooltip={shell.mode !== 'chat' ? 'Open a chat to export it' : exportDisabled ? 'Nothing to export yet' : 'Save this conversation to a file'}
          >
            <Icon name="download" size={15} /> Export transcript
          </button>
          <div class="appmenusep"></div>
          <button class="appmenuitem" role="menuitem" onclick={() => { shell.appMenuOpen = false; shell.showSettings = true }} type="button" use:tooltip={'Set up providers, documents and the app'}>
            <Icon name="settings" size={15} /> Settings
          </button>
          <button class="appmenuitem" role="menuitem" onclick={() => { shell.appMenuOpen = false; shell.showShortcuts = true }} type="button" use:tooltip={'List the keys that work in the app'}>
            <Icon name="keyboard" size={15} /> Keyboard shortcuts
          </button>
          <div class="appmenusep"></div>
          <button class="appmenuitem" role="menuitem" onclick={() => { shell.appMenuOpen = false; shell.showAbout = true }} type="button" use:tooltip={'Show the version and what the app is'}>
            <Icon name="info" size={15} /> About Provenote
          </button>
        </div>
      {/if}
    </div>
    <!-- Settings sits beside the menu, with the app's other controls (ADR-065 choice 7): the right
         end of the bar is the window's frame, the wordmark and the window controls. -->
    <button class="tb-btn" onclick={() => (shell.showSettings = !shell.showSettings)} aria-label="Settings" aria-expanded={shell.showSettings} use:tooltip={'Open or close Settings: provider and model, documents, retrieval (Ctrl/⌘ ,)'} type="button">
      <Icon name="settings" size={17} />
    </button>
    <!-- Sidebar toggle: a wide window collapses it inline; a narrow one opens it over the screen,
         and the same button puts it away (the bar stays in reach above it). -->
    <button
      class="tb-btn hide-mobile"
      onclick={toggleSidebarCollapsed}
      aria-label={sidebarPrefs.collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
      aria-expanded={!sidebarPrefs.collapsed}
      use:tooltip={sidebarPrefs.collapsed ? 'Show the sidebar again' : 'Hide the sidebar to give this screen more room'}
      type="button"><Icon name="panel-left" size={16} /></button
    >
    <button
      class="tb-btn only-mobile"
      onclick={() => (shell.sidebarOpen = !shell.sidebarOpen)}
      aria-label={shell.sidebarOpen ? 'Close sidebar' : 'Open sidebar'}
      aria-expanded={shell.sidebarOpen}
      use:tooltip={shell.sidebarOpen ? 'Put the sidebar away' : 'Show the sidebar over this screen'}
      type="button"><Icon name="panel-left" size={16} /></button
    >
    <!-- Search sits with the sidebar toggle, ahead of back/forward: it opens a navigation overlay,
         so it belongs with the other navigation affordances. -->
    <button class="tb-btn" onclick={onOpenSearch} aria-label="Search chats and documents" use:tooltip={'Find a chat or a document by its words (Ctrl/⌘ K)'} type="button">
      <Icon name="search" size={16} />
    </button>
    <button
      class="tb-btn"
      onclick={onNavBack}
      disabled={!canBack}
      aria-label="Back"
      use:tooltip={'Go back to the screen before this one (Alt+←)'}
      type="button"><Icon name="arrow-left" size={16} /></button
    >
    <button
      class="tb-btn"
      onclick={onNavForward}
      disabled={!canForward}
      aria-label="Forward"
      use:tooltip={'Go forward again (Alt+→)'}
      type="button"><Icon name="arrow-right" size={16} /></button
    >
  </div>
  </div>

  <!-- Mode tabs (Chat/Library/Graph) — moved out of the sidebar into the toolbar. Each tab has an
       aria-label equal to its label: under 780px the label is hidden and only the icon shows. -->
  <div class="tb-modes" role="tablist" aria-label="Workspace">
    <button
      class="tb-mode"
      class:active={shell.mode === 'chat'}
      role="tab"
      aria-selected={shell.mode === 'chat'}
      aria-label="Chat"
      onclick={() => onSelectMode('chat')}
      use:tooltip={'Ask questions of your documents (Ctrl/⌘ 1)'}
      type="button"><Icon name="message-square" size={15} /><span class="tb-modelabel">Chat</span></button
    >
    <button
      class="tb-mode"
      class:active={shell.mode === 'library'}
      role="tab"
      aria-selected={shell.mode === 'library'}
      aria-label="Library"
      onclick={() => onSelectMode('library')}
      use:tooltip={'Browse and manage your documents (Ctrl/⌘ 2)'}
      type="button"><Icon name="library" size={15} /><span class="tb-modelabel">Library</span></button
    >
    <!-- Hidden for 0.6 — see core/features.ts GRAPH_TAB_ENABLED for why, and to bring it back. -->
    {#if GRAPH_TAB_ENABLED}
      <button
        class="tb-mode"
        class:active={shell.mode === 'graph'}
        role="tab"
        aria-selected={shell.mode === 'graph'}
        aria-label="Graph"
        onclick={() => onSelectMode('graph')}
        use:tooltip={'See how the concepts in your library connect (Ctrl/⌘ 3)'}
        type="button"><Icon name="waypoints" size={15} /><span class="tb-modelabel">Graph</span></button
      >
    {/if}
  </div>

  <div class="tb-side end">
  <div class="tb-cluster">
    <!-- Brand = identity anchor only (small mark + wordmark), parked on the right before the window
         controls. The corpus/model status lives in the bottom status bar — ambient, not navigation. -->
    <div class="brand">
      <span class="mark"><img src={appMark} alt="" width="26" height="26" /></span>
      <div class="brandtext">
        <span class="wordmark">proven<span class="wm-accent">ote</span></span>
      </div>
    </div>
  </div>
  <WindowControls />
  </div>
</div>

<style>
  /* ---- top toolbar (browser-chrome shell) ---- */
  .topbar {
    /* Read by WindowControls to sit flush with the window's edges. */
    --tb-pad-y: 0.45rem;
    --tb-pad-x: 0.7rem;
    flex: none;
    display: flex;
    align-items: center;
    gap: var(--space-3);
    padding: var(--tb-pad-y) var(--tb-pad-x);
    border-bottom: 1px solid var(--border);
    background: var(--bg);
  }
  .tb-cluster {
    display: flex;
    align-items: center;
    gap: 0.12rem;
    flex: none;
  }
  .tb-side {
    flex: 1 1 0;
    display: flex;
    align-items: center;
    align-self: stretch;
    gap: var(--space-3);
  }
  .tb-side.end {
    justify-content: flex-end;
  }
  .tb-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font: inherit;
    cursor: pointer;
    border: 1px solid transparent;
    background: none;
    color: var(--fg-2);
    border-radius: 8px;
    padding: 0.32rem;
  }
  .tb-btn:hover:not(:disabled),
  .tb-btn.on {
    color: var(--fg);
    background: var(--surface-2);
  }
  .tb-btn:disabled {
    opacity: 0.32;
    cursor: default;
  }
  .menuwrap {
    position: relative;
    display: inline-flex;
  }
  .only-mobile {
    display: none;
  }
  @media (max-width: 720px) {
    .hide-mobile {
      display: none;
    }
    .only-mobile {
      display: inline-flex;
    }
  }
  /* App menu (☰) dropdown — mirrors the library sort menu idiom. */
  .menu-backdrop {
    position: fixed;
    inset: 0;
    z-index: 60; /* above the dialogs' layers (from 40) */
  }
  .appmenu {
    position: absolute;
    z-index: 61;
    top: calc(100% + 6px);
    left: 0;
    min-width: 212px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: var(--shadow-2);
    padding: 0.3rem;
    display: flex;
    flex-direction: column;
    gap: 0.05rem;
  }
  .appmenuitem {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    width: 100%;
    padding: 0.45rem 0.55rem;
    border: none;
    background: none;
    color: var(--fg);
    border-radius: 6px;
    cursor: pointer;
    font: inherit;
    font-size: var(--text-md);
    text-align: left;
  }
  .appmenuitem:hover:not(:disabled) {
    background: var(--surface-2);
  }
  .appmenuitem:disabled {
    opacity: 0.45;
    cursor: default;
  }
  .appmenusep {
    height: 1px;
    background: var(--border);
    margin: 0.25rem 0.3rem;
  }
  /* Mode tabs — segmented control in the toolbar. */
  .tb-modes {
    display: flex;
    align-items: center;
    gap: var(--space-1);
    flex: none;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 2px;
    background: var(--surface);
  }
  .tb-mode {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    border: none;
    border-radius: 7px;
    padding: 0.28rem var(--space-3);
    background: none;
    color: var(--fg-2);
  }
  .tb-mode:hover {
    color: var(--fg);
  }
  .tb-mode.active {
    background: var(--bg);
    color: var(--fg);
    font-weight: 600;
    box-shadow: var(--shadow-1);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    flex: none;
    min-width: 0;
  }
  .mark {
    flex: none;
    width: 28px;
    height: 28px;
    border-radius: 8px;
    overflow: hidden;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: var(--shadow-1);
  }
  .mark img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .brandtext {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .wordmark {
    font-family: var(--font-serif);
    font-size: 1.1rem; /* off the scale on purpose: the app's name, drawn (ui-rules.allow.ts) */
    line-height: 1.15;
    color: var(--fg);
    white-space: nowrap;
  }
  .wm-accent {
    color: var(--accent-wordmark);
  }
  /* Toolbar crowding: drop the tab labels (icon-only) then the wordmark, keeping the mark. */
  @media (max-width: 780px) {
    .tb-modelabel {
      display: none;
    }
    .tb-mode {
      padding: 0.28rem 0.45rem;
    }
    .brandtext {
      display: none;
    }
  }
  /* Larger text (Settings > General) crowds the bar sooner. */
  @media (max-width: 940px) {
    :global([data-text]) .tb-modelabel,
    :global([data-text]) .brandtext {
      display: none;
    }
  }
  @media (max-width: 440px) {
    :global([data-text]) .brand {
      display: none;
    }
    :global([data-text]) .tb-mode {
      padding-inline: 0.3rem;
    }
  }
</style>
