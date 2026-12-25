<script lang="ts">
  // The status bar's second half (walk of 2026-12-23): the model that answers, with a dot of its
  // own, and a small menu that opens upward from it. The menu says the state in words, where the
  // text goes and who bills, and leads to *Provider & model*. Opening it asks a local server again,
  // so what it says is not older than the press.
  import { getSetup } from '../lib/core/api'
  import type { Health } from '../lib/core/types'
  import { modelState, setupOf } from '../lib/shell/modelstate'
  import { shell } from '../lib/shell/shell.svelte'
  import { modelLine } from '../lib/shell/statusline'
  import { tooltip } from '../lib/shell/tooltip'

  let { health }: { health: Health } = $props()

  const setup = $derived(setupOf(shell.setup, health.model))
  const model = $derived(modelState(setup, health.model, shell.lastAnswer))
  const text = $derived(model.trouble ?? modelLine(health))
  const fullName = $derived(health.model.slice(health.model.indexOf('/') + 1))
  const provider = $derived(setup?.active_name ?? '')

  let open = $state(false)
  let checking = $state(false)
  let box = $state<HTMLElement>()
  let button = $state<HTMLButtonElement>()
  let panel = $state<HTMLElement>()

  $effect(() => panel?.focus())

  function toggle(): void {
    open = !open
    if (open && model.canAsk) void check()
  }

  function close(): void {
    open = false
    button?.focus()
  }

  async function check(): Promise<void> {
    if (checking) return
    checking = true
    try {
      shell.setup = await getSetup()
    } catch {
      // Provenote's own engine did not answer: the library's half of the bar says so.
    } finally {
      checking = false
    }
  }

  function checkNow(): void {
    if (shell.lastAnswer?.ok === false) shell.lastAnswer = null // asked anew: the old failure goes
    void check()
  }

  function onKey(e: KeyboardEvent): void {
    if (!open || e.key !== 'Escape') return
    e.preventDefault()
    e.stopPropagation()
    close()
  }

  const outside = (at: EventTarget | null): boolean => !(at instanceof Node && box?.contains(at))

  function openProviders(): void {
    open = false
    shell.settingsSection = 'models'
    shell.showSettings = true
  }
</script>

<svelte:window onpointerdown={(e) => { if (open && outside(e.target)) open = false }} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
  class="model"
  bind:this={box}
  onkeydown={onKey}
  onfocusout={(e) => { if (open && e.relatedTarget && outside(e.relatedTarget)) open = false }}
>
  <button
    class="modelbtn"
    bind:this={button}
    onclick={toggle}
    aria-haspopup="dialog"
    aria-expanded={open}
    use:tooltip={open ? 'Close this' : 'Show whether the model answers and where your text goes'}
    type="button"
  >
    <span class="status-dot {model.tone}" aria-hidden="true"></span>
    <span class="status-meta" class:down={model.tone === 'down'} role="status">{text}</span>
  </button>

  {#if open}
    <div class="panel" role="dialog" aria-label="The model that answers" tabindex="-1" bind:this={panel}>
      <p><strong>{fullName}</strong>{provider ? ` on ${provider}` : ''}</p>
      <p class="said"><span class="status-dot {checking ? 'unknown' : model.tone}" aria-hidden="true"></span>{checking ? 'Checking…' : model.said}</p>
      <p>{health.text_sentence}</p>
      {#if setup?.active_billing}<p>{setup.active_billing}</p>{/if}
      <div class="acts">
        {#if model.canAsk}
          <button class="btn" onclick={checkNow} disabled={checking} type="button" use:tooltip={'Ask the model’s server again whether it answers'}>Check now</button>
        {/if}
        <button class="btn" onclick={openProviders} type="button" use:tooltip={'Open Settings where you choose what answers'}>Provider & model</button>
      </div>
    </div>
  {/if}
</div>

<style>
  .model {
    position: relative;
    display: flex;
    min-width: 0;
  }
  .modelbtn {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    min-width: 0;
    min-height: 24px;
    padding: 0 var(--space-2);
    border: none;
    border-radius: var(--radius-sm);
    background: none;
    color: var(--fg-2);
    font: inherit;
    cursor: pointer;
  }
  .modelbtn:hover,
  .modelbtn[aria-expanded='true'] {
    background: var(--surface-2);
  }
  .status-meta {
    font-variant-numeric: normal; /* even-width digits pull a model's name apart */
  }
  .status-meta.down {
    color: var(--danger);
  }
  .panel {
    position: absolute;
    z-index: 30;
    left: 0;
    bottom: calc(100% + 6px);
    width: 21rem;
    max-width: calc(100vw - 1.8rem);
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-3);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    box-shadow: var(--shadow-2);
    font-size: var(--text-sm);
    color: var(--fg-2);
  }
  .panel:focus {
    outline: none;
  }
  .panel p {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .panel strong {
    color: var(--fg);
  }
  .said {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    color: var(--fg);
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
    margin-top: var(--space-1);
  }
  @media (max-width: 780px) {
    /* The bar holds the panel then, so it cannot start past the window's middle. */
    .model {
      position: static;
    }
    .panel {
      left: 0.9rem;
    }
  }
</style>
