<script lang="ts">
  // The model of one provider. Ollama answers only with a model that is installed, so its models are
  // a list and nothing else. Any other provider is a list too, with a box to type in when its server
  // named no models or on *Type another name…*: names change, and one the server does not list is
  // still saved (inform, don't block). What the choice means stands under it.
  import { tick } from 'svelte'
  import type { ProviderReadiness } from '../../lib/core/types/setup'
  import type { ProviderDesk } from '../../lib/settings/providers.svelte'
  import { DEFAULT_CLAUDE_MODEL, listsModel, modelOptions, unlistedModel } from '../../lib/settings/setup'
  import { tooltip } from '../../lib/shell/tooltip'

  let { desk, p, label = '' }: { desk: ProviderDesk; p: ProviderReadiness; /** Shown above it; unnamed, the field is still named to a screen reader. */ label?: string } = $props()

  const TYPE = '\u0000type'
  let typing = $state(false)
  const model = $derived(desk.models[p.id] ?? '')
  const installedOnly = $derived(p.kind === 'ollama')
  const list = $derived(installedOnly || (!typing && listsModel(model, p.models)))
  let box = $state<HTMLInputElement | null>(null)

  async function type(): Promise<void> {
    typing = true
    await tick()
    box?.focus()
    box?.select()
  }

  function backToList(): void {
    typing = false
    if (!listsModel(model, p.models)) desk.models[p.id] = p.models[0]
  }
</script>

<div class="choice">
  {#if label}<label class="set-name" for="model-{p.id}">{label}</label>{/if}
  {#if list}
    <select
      id="model-{p.id}"
      class="set-input"
      aria-label={label ? undefined : 'Model'}
      value={model}
      disabled={desk.busy || (installedOnly && p.models.length === 0)}
      onchange={(e) => {
        if (e.currentTarget.value === TYPE) void type()
        else desk.models[p.id] = e.currentTarget.value
      }}
    >
      {#each modelOptions(model, p.models) as m (m)}<option value={m}>{m}</option>{/each}
      {#if !installedOnly}<option value={TYPE}>Type another name…</option>{/if}
    </select>
  {:else}
    <!-- A datalist, so the server's list still helps while typing. -->
    <input
      id="model-{p.id}"
      class="set-input"
      list="models-{p.id}"
      aria-label={label ? undefined : 'Model'}
      bind:this={box}
      bind:value={desk.models[p.id]}
      placeholder={p.kind === 'claude' ? DEFAULT_CLAUDE_MODEL : 'Type a model’s name'}
      spellcheck="false"
      disabled={desk.busy}
    />
    <datalist id="models-{p.id}">
      {#each p.models as m (m)}<option value={m}></option>{/each}
    </datalist>
  {/if}
</div>
{#if !list && p.models.length}
  <p class="set-hint about">
    {unlistedModel(model, p.models) ?? ''}
    <button class="btn" type="button" onclick={backToList} disabled={desk.busy} use:tooltip={'Pick one of the models the server listed instead'}>Back to the list</button>
  </p>
{/if}
{#if p.remote[model.trim()]}
  <p class="set-warn about">This model runs on {p.remote[model.trim()]}, not on this computer, and Ollama bills it.</p>
{/if}

<style>
  .choice {
    flex: 0 1 17rem;
    min-width: 0;
  }
  .choice .set-name {
    margin-bottom: var(--space-1);
  }
  .about {
    flex: 1 1 100%;
    order: 1;
  }
</style>
