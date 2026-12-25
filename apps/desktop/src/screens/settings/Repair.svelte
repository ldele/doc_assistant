<script lang="ts">
  // Settings > Storage > Repair (ADR-062, choices 3 to 5): what is wrong with the library, what
  // can be done about it, and what earlier repairs set aside. It is drawn whenever the engine
  // answers, its library open or not.
  //
  // Nothing moves from here: a repair is asked for, the question says what moves where, and then
  // the shell starts the engine again, which does it before it opens anything. In a browser and in
  // development there is no engine to start again, so those buttons say so.
  import type { RepairPreview, RepairState } from '../../lib/core/types'
  import { checkLibrary, getRepair, indexUnindexed, showSetAside } from '../../lib/core/api/repair'
  import { markRepair, restartEngine, takeRepairMark } from '../../lib/core/tauri'
  import { formatBytes } from '../../lib/settings/corpus'
  import { REPAIR_VERBS, fileName, outcomeLine, repairQuestion, unindexedLine } from '../../lib/settings/repair'
  import { shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Dialog from '../../shell/Dialog.svelte'

  let {
    busy,
    canRestart,
  }: {
    /** A run is going: the library is in use. */
    busy: boolean
    /** There is an engine the shell can start again. */
    canRestart: boolean
  } = $props()

  let found = $state<RepairState | null>(null)
  let error = $state<string | null>(null)
  let checking = $state(false)
  let asked = $state<RepairPreview | null>(null)
  let restarting = $state(false)
  let restartError = $state<string | null>(null)

  const ready = $derived(shell.status === 'ready')
  const reason = $derived(shell.opening?.status === 'repair' ? shell.opening.reason : null)
  const waiting = $derived(found ? unindexedLine(found) : null)
  const blocked = $derived(
    !canRestart ? 'Works in the installed app' : busy ? 'Waits for the indexing run to end' : null,
  )

  // Read again when the library opens or fails to, and when a run has ended.
  $effect(() => {
    void [shell.status, shell.opening?.status, busy]
    void read(getRepair)
  })

  async function read(ask: () => Promise<RepairState>): Promise<void> {
    try {
      found = await ask()
      error = null
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    }
  }

  async function check(): Promise<void> {
    checking = true
    await read(checkLibrary)
    checking = false
  }

  async function restart(p: RepairPreview | null): Promise<void> {
    restarting = true
    restartError = null
    try {
      if (p) markRepair()
      await restartEngine(p?.action ?? null)
      window.location.reload()
    } catch (e) {
      takeRepairMark() // nothing was started, so no outcome to come back to
      restartError = String(e)
      restarting = false
    }
  }

  async function act(what: () => Promise<unknown>): Promise<void> {
    try {
      await what()
      await read(getRepair)
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    }
  }
</script>

{#snippet offer(p: RepairPreview)}
  <div class="set-row">
    <div class="set-what">
      <span class="set-name">{p.label}</span>
      <p class="set-hint">{p.keeps}</p>
    </div>
    <div class="set-control">
      <button class="btn" type="button" onclick={() => (asked = p)} disabled={blocked !== null} use:tooltip={blocked ?? 'See what would move, and where, before anything does'}>
        {REPAIR_VERBS[p.action]}…
      </button>
    </div>
  </div>
{/snippet}

<h4 class="set-head">Repair</h4>
<div class="set-box" data-set="repair">
  {#if found?.outcome}
    <div class="set-row" role="status">
      <p class={found.outcome.refused ? 'set-warn' : 'set-ok'}>{outcomeLine(found.outcome)}</p>
    </div>
  {/if}
  {#if reason}
    <div class="set-row">
      <div class="set-what">
        <span class="set-name">This library is not open</span>
        <p class="set-warn">{reason}</p>
      </div>
      <div class="set-control">
        <button class="btn" type="button" onclick={() => void restart(null)} disabled={blocked !== null || restarting} use:tooltip={blocked ?? 'Start the engine again and open the library as it is'}>
          {restarting && !asked ? 'Starting…' : 'Try again'}
        </button>
      </div>
    </div>
  {:else}
    <div class="set-row">
      <div class="set-what" aria-live="polite">
        <span class="set-name">Check for damage</span>
        <p class={found?.fault ? 'set-warn' : 'set-hint'}>
          {found?.checked ?? 'Reads the whole library and changes nothing. A large one takes a while.'}
        </p>
      </div>
      <div class="set-control">
        <button class="btn" type="button" onclick={() => void check()} disabled={!ready || checking || busy} use:tooltip={!ready ? 'Waits for the library to open' : busy ? 'Waits for the indexing run to end' : 'Look for damage in the database and the search index'}>
          {checking ? 'Checking…' : 'Check'}
        </button>
      </div>
    </div>
  {/if}
  {#each found?.repairs ?? [] as p (p.action)}{@render offer(p)}{/each}
  {#if waiting && ready}
    <div class="set-row">
      <div class="set-what">
        <span class="set-name">Documents search cannot find</span>
        <p class="set-warn">{waiting}</p>
      </div>
      {#if found?.unindexed}
        <div class="set-control">
          <button class="btn" type="button" onclick={() => void act(indexUnindexed)} disabled={busy} use:tooltip={busy ? 'An indexing run is going' : 'Read these documents again from their files'}>
            Index them
          </button>
        </div>
      {/if}
    </div>
  {/if}
  {#if found?.reset}{@render offer(found.reset)}{/if}
  {#each found?.set_aside ?? [] as s (s.path)}
    <div class="set-row">
      <div class="set-what">
        <span class="set-name">Set aside: {fileName(s.path)}</span>
        <p class="set-path place">{s.path}</p>
        <p class="set-hint">{formatBytes(s.bytes)}. Yours to keep or delete; the app never does.</p>
      </div>
      <div class="set-control">
        <button class="btn" type="button" onclick={() => void act(() => showSetAside(s.path))} use:tooltip={'Show it in the file manager'}>Show in folder</button>
      </div>
    </div>
  {/each}
  {#if error || (restartError && !asked)}
    <div class="set-row"><p class="set-err" role="alert">{error ?? restartError}</p></div>
  {/if}
</div>

{#if asked}
  {@const p = asked}
  <Dialog labelledby="repair-title" width="34rem" locked={restarting} onClose={() => (asked = null)}>
    <h2 class="dialog-title" id="repair-title">{p.label}?</h2>
    {#each repairQuestion(p) as line (line)}<p class="line">{line}</p>{/each}
    <p class="line">The app starts its engine again to do this.</p>
    {#if restartError}<p class="set-err" role="alert">{restartError}</p>{/if}
    <div class="dialog-actions">
      <button class="btn" type="button" onclick={() => (asked = null)} disabled={restarting} use:tooltip={'Close and change nothing'}>Cancel</button>
      <button class="btn btn-primary" type="button" onclick={() => void restart(p)} disabled={restarting} use:tooltip={'Go ahead as described above'}>
        {restarting ? 'Starting…' : REPAIR_VERBS[p.action]}
      </button>
    </div>
  </Dialog>
{/if}

<style>
  .place {
    margin: 0.1rem 0 0;
  }
  .line {
    margin: 0;
    font-size: var(--text-md);
    line-height: 1.55;
    color: var(--fg-2);
    overflow-wrap: anywhere;
  }
</style>
