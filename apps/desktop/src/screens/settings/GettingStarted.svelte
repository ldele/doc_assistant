<script lang="ts">
  // Settings > Getting started: what this install still needs, and the page that does each job
  // (ADR-034, amended 2026-11-01). Two rows and no form: everything about models lives in Provider
  // & model, so a first run has one place to look.
  //
  // The rows are `/api/setup`'s steps as the backend worded them, so this renders a verdict rather
  // than forming one. It reads `shell.setup`, the one the page list's badge and the chat banner read, so
  // the three cannot disagree.
  import { getSetup } from '../../lib/core/api'
  import Icon from '../../shell/Icon.svelte'
  import { shell } from '../../lib/shell/shell.svelte'
  import { waitingLine } from '../../lib/shell/startup'
  import { stepLink, type SettingsSectionId } from '../../lib/settings/sections'
  import { setupSummary, stepTone } from '../../lib/settings/setup'
  import { tooltip } from '../../lib/shell/tooltip'

  let { onOpen }: { onOpen: (section: SettingsSectionId) => void } = $props()

  let loadError = $state<string | null>(null)

  // What the shell last read can be old: Ollama may have stopped since. The rows keep that reading
  // until this one lands, which with nothing listening takes the probe's whole budget.
  void refresh()

  async function refresh(): Promise<void> {
    try {
      shell.setup = await getSetup()
      loadError = null
    } catch (e) {
      loadError = e instanceof Error ? e.message : String(e)
    }
  }
</script>

<section>
  {#if shell.setup}
    <h4>{setupSummary(shell.setup)}</h4>
    <p class="sub">
      {shell.setup.ready
        ? 'It can answer from your documents.'
        : 'Searching your documents runs on this computer. Writing the answer needs a model.'}
    </p>

    <ul class="set-box rows">
      {#each shell.setup.steps as step (step.id)}
        {@const tone = stepTone(step)}
        {@const link = stepLink(step.id)}
        <li class="set-row">
          <span class="mark {tone}" aria-hidden="true">
            {#if tone === 'ok'}
              <Icon name="check" size={14} />
            {:else if tone === 'down'}
              <Icon name="x" size={14} />
            {/if}
          </span>
          <div class="set-what">
            <strong class="set-name">{step.title}</strong>
            <p class="set-hint">{step.detail}</p>
          </div>
          <div class="set-control">
            <span class="set-pill {tone}">{step.status}</span>
            {#if link}
              <button type="button" class="btn" onclick={() => onOpen(link.section)} use:tooltip={'Open the page where this step is done'}>{link.label}</button>
            {/if}
          </div>
        </li>
      {/each}
    </ul>
  {:else if shell.status !== 'ready'}
    <!-- Before the engine answers the read can only fail (KI-93). The shell reads the setup state
         when the engine comes up, and this page fills from it. -->
    <p class="muted" role="status">
      {waitingLine(shell.opening)}
    </p>
  {:else if loadError}
    <p class="set-err" role="alert">Couldn't read the setup state: {loadError}</p>
  {:else}
    <p class="muted">Checking…</p>
  {/if}
</section>

<style>
  h4 {
    margin: 0;
    font-size: 1rem;
  }
  .sub {
    margin: 0.25rem 0 0.8rem;
    font-size: 0.8rem;
    color: var(--fg-2);
  }
  .rows {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .mark {
    flex: none;
    width: 1.5rem;
    height: 1.5rem;
    border-radius: 50%;
    border: 1.5px solid var(--border);
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .mark.ok {
    color: var(--ok-fg);
    border-color: var(--ok-fg);
  }
  .mark.down {
    color: var(--danger);
    border-color: var(--danger);
  }
</style>
