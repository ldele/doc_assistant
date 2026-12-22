<script lang="ts">
  // Bottom status bar (ambient, full-width): connection dot, then the two things a person
  // wonders about: is my library loaded, and does my text leave this computer (`statusline.ts`).
  // Thin and quiet so it never competes with the chat composer sitting just above it.
  //
  // Zero props by design — it renders `shell.status` / `shell.health`, which the readiness gate in
  // App.svelte writes. Ambient status, not navigation.
  //
  // One action of its own: when the engine in use stopped answering at the last probe, the bar
  // says so beside the model, with *Check now* to ask again (0.8.0 walk, items 11 and 12). The
  // probe asks only servers on this computer; App re-runs it when the window comes to the front.
  import { shell } from '../lib/shell/shell.svelte'
  import { getSetup } from '../lib/core/api'
  import { answersYet, engineDown } from '../lib/settings/setup'
  import { openingLine } from '../lib/shell/startup'
  import { readyLine } from '../lib/shell/statusline'
  import { tooltip } from '../lib/shell/tooltip'
  import IngestChip from './IngestChip.svelte'
  import PendingAddChip from './PendingAddChip.svelte'

  const down = $derived(engineDown(shell.setup))
  const line = $derived(shell.health ? readyLine(shell.health, answersYet(shell.setup)) : null)
  let checking = $state(false)

  function openStorage(): void {
    shell.settingsSection = 'storage'
    shell.showSettings = true
  }

  async function checkNow(): Promise<void> {
    if (checking) return
    checking = true
    try {
      shell.setup = await getSetup()
    } catch {
      // The engine itself did not answer: the dot and the line beside it already say so.
    } finally {
      checking = false
    }
  }
</script>

<div class="statusbar" role="status" aria-live="polite">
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
  {#if shell.status === 'ready' && line}
    <span class="status-meta" title={line.detail}>{line.text}</span>
    {#if down}
      <span class="status-meta err">{down}</span>
      <button class="btn check" onclick={checkNow} disabled={checking} type="button" use:tooltip={'Ask the engine again whether it answers'}>
        {checking ? 'Checking…' : 'Check now'}
      </button>
    {/if}
  {:else if shell.opening}
    <!-- The engine answers and the library is not open yet, or cannot be (ADR-062 choice 8). -->
    <span class="status-meta" class:err={shell.opening.status === 'repair'}>{openingLine(shell.opening)}</span>
    {#if shell.opening.status === 'repair'}
      <button class="btn check" onclick={openStorage} type="button" use:tooltip={'See which library is open, and open another one'}>
        Open another library…
      </button>
    {/if}
  {:else if shell.startupPhase === 'lost'}
    <span class="status-meta err" title="The app keeps asking on its own and carries on when the engine answers. If it does not come back, restart the app.">
      the engine stopped answering — retrying. Restart the app if it does not come back.
    </span>
  {:else if shell.startupPhase === 'connecting'}
    <span class="status-meta">starting the engine…</span>
  {:else if shell.startupPhase === 'slow'}
    <!-- Kept short on purpose: this bar is nowrap + ellipsis, so a long sentence is simply cut. -->
    <span class="status-meta" title="A first launch unpacks a large model bundle before the engine can answer.">
      starting the engine — a first launch can take a minute…
    </span>
  {:else}
    <span class="status-meta err" title="The app keeps retrying on its own. If the engine never arrives, restart the app.">
      still starting — retrying. Restart the app if it never arrives.
    </span>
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
  .status-dot {
    flex: none;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--fg-2);
  }
  .status-dot.ok {
    background: var(--ok-fg);
  }
  .status-dot.wait {
    background: var(--warn-fg);
  }
  .status-dot.off {
    background: var(--danger);
  }
  .status-meta {
    font-variant-numeric: tabular-nums;
    font-size: var(--text-meta);
    color: var(--fg-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
  }
  .status-meta.err {
    color: var(--warn-fg);
  }
  /* The bar is one thin line, so its one button is sized to the line's text. */
  .check {
    font-size: var(--text-meta);
    min-height: 24px;
    padding: 0 var(--space-2);
  }
</style>
