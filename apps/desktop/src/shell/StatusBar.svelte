<script lang="ts">
  // Bottom status bar (ambient, full-width): the two things a person wonders about, each with a dot
  // of its own: is my library loaded, and can the model answer and does my text leave this computer
  // (`ModelMenu.svelte`). One dot for both stayed green while Ollama was closed (walk, 2026-12-23).
  // Thin and quiet so it never competes with the chat composer sitting just above it.
  //
  // Zero props by design — it renders `shell.status` / `shell.health`, which the readiness gate in
  // App.svelte writes. Ambient status, not navigation.
  //
  // The model's half is drawn once the library is open: until then the first half says what is
  // happening. App probes a local model's server again when the window comes to the front.
  import { restartEngine } from '../lib/core/tauri'
  import { currentTrouble, shell } from '../lib/shell/shell.svelte'
  import { openingLine } from '../lib/shell/startup'
  import { libraryLine } from '../lib/shell/statusline'
  import { tooltip } from '../lib/shell/tooltip'
  import { changeZoom, zoom } from '../lib/shell/zoom.svelte'
  import IngestChip from './IngestChip.svelte'
  import ModelMenu from './ModelMenu.svelte'
  import PendingAddChip from './PendingAddChip.svelte'

  const trouble = $derived(currentTrouble())
  const damaged = $derived(shell.opening?.fault === 'damaged' || shell.opening?.fault === 'index_damaged')
  const ownEngine = $derived(shell.engine !== null && shell.engine.state !== 'development')

  // An engine that went silent without ending: the shell can start it again.
  async function startAgain(): Promise<void> {
    try {
      await restartEngine()
      window.location.reload()
    } catch (e) {
      console.error('the engine was not started', e)
    }
  }

  function openStorage(): void {
    shell.settingsSection = 'storage'
    shell.showSettings = true
  }
</script>

<div class="statusbar">
  <span
    class="status-dot"
    class:ok={shell.status === 'ready'}
    class:wait={shell.status === 'connecting'}
    class:off={shell.status === 'down'}
    aria-hidden="true"
  ></span>
  <!-- KI-39: this used to read "backend unreachable. Run `just api`" — a task runner and a repo
       recipe that a tester who installed an .exe does not have. The app's ONLY failure message
       asked for something that cannot exist on the machine showing it. Each line below is
       actionable by the person reading it, and none of them claims the wait is over: the gate
       keeps polling through every one of these states. -->
  <div class="library" role="status">
    {#if shell.status === 'ready' && shell.health}
      <span class="status-meta">{libraryLine(shell.health)}</span>
    {:else if shell.opening}
      <!-- The engine answers and the library is not open yet, or cannot be (ADR-062 choice 8). -->
      <span class="status-meta" class:err={shell.opening.status === 'repair'}>{openingLine(shell.opening)}</span>
      {#if shell.opening.status === 'repair'}
        <button class="btn check" onclick={openStorage} type="button" use:tooltip={damaged ? 'See what can be repaired, and what would move' : 'See which library is open, and open another one'}>
          {damaged ? 'Repair' : 'Open another library…'}
        </button>
      {/if}
    {:else if trouble}
      <!-- Said in full in a window of its own, which this opens again (ADR-062). -->
      <span class="status-meta err">{trouble.title}</span>
      <button class="btn check" onclick={() => (shell.troubleClosed = null)} type="button" use:tooltip={'See what happened and what you can do'}>What can I do?</button>
    {:else if shell.startupPhase === 'lost'}
      <span class="status-meta err" title="The app keeps asking on its own and carries on when the engine answers.">
        the engine stopped answering. Asking again…
      </span>
      {#if ownEngine}
        <button class="btn check" onclick={() => void startAgain()} type="button" use:tooltip={'End the engine and start it again; the window loads again'}>Start it again</button>
      {/if}
    {:else if shell.startupPhase === 'connecting'}
      <span class="status-meta">starting the engine…</span>
    {:else if shell.startupPhase === 'slow'}
      <!-- Kept short on purpose: this bar is nowrap + ellipsis, so a long sentence is simply cut. -->
      <span class="status-meta" title="A first launch unpacks a large model bundle before the engine can answer.">
        starting the engine — a first launch can take a minute…
      </span>
    {:else}
      <span class="status-meta err" title="The app keeps asking on its own and carries on when the engine answers.">
        the engine has not answered yet. Asking again…
      </span>
    {/if}
  </div>
  {#if shell.status === 'ready' && shell.health}<ModelMenu health={shell.health} />{/if}
  {#if zoom.percent !== 100}
    <button class="btn btn-quiet check" onclick={() => changeZoom('zoom-reset')} type="button" use:tooltip={'Go back to 100 %'}>
      Zoom {zoom.percent} %
    </button>
  {/if}

  <!-- Right-hand end of the same bar: a run in flight, when there is one. Renders nothing at all
       when idle, so the bar keeps its quiet resting state. -->
  <PendingAddChip />
  <IngestChip />
</div>

<style>
  /* ---- bottom status bar (ambient) ---- */
  .statusbar {
    flex: none;
    /* The ingest chip's detail panel anchors to this bar (it opens upward, since the bar is the
       app's last row), so the bar has to be the positioned ancestor. */
    position: relative;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.25rem 0.9rem;
    border-top: 1px solid var(--border);
    background: var(--bg);
    min-height: 1.6rem;
  }
  .library {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    min-width: 0;
  }
  .status-meta.err {
    color: var(--warn-fg);
  }
  /* The bar is one thin line, so its buttons are sized to the line's text. */
  .check {
    font-size: var(--text-meta);
    min-height: 24px;
    padding: 0 var(--space-2);
  }
</style>
