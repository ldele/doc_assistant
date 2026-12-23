<script lang="ts">
  // The model of one provider: a list when its server named its models, a box to type in when it did
  // not, or when *Type another name…* is chosen (a name the server does not list is still saved:
  // inform, don't block). What the choice means stands under it.
  import type { ProviderReadiness } from '../../lib/core/types/setup'
  import type { ProviderDesk } from '../../lib/settings/providers.svelte'
  import { DEFAULT_CLAUDE_MODEL, listsModel, unlistedModel } from '../../lib/settings/setup'

  let { desk, p, label = '' }: { desk: ProviderDesk; p: ProviderReadiness; /** Shown above it; unnamed, the field is still named to a screen reader. */ label?: string } = $props()

  const TYPE = '\u0000type'
  let typing = $state(false)
  const model = $derived(desk.models[p.id] ?? '')
  const list = $derived(!typing && listsModel(model, p.models))
  const placeholder = $derived(
    p.kind === 'ollama' ? 'llama3.1:8b' : p.kind === 'claude' ? DEFAULT_CLAUDE_MODEL : 'Type a model’s name',
  )
</script>

<div class="choice">
  {#if label}<label class="set-name" for="model-{p.id}">{label}</label>{/if}
  {#if list}
    <select
      id="model-{p.id}"
      class="set-input"
      aria-label={label ? undefined : 'Model'}
      value={model}
      disabled={desk.busy}
      onchange={(e) => {
        if (e.currentTarget.value === TYPE) typing = true
        else desk.models[p.id] = e.currentTarget.value
      }}
    >
      {#each p.models as m (m)}<option value={m}>{m}</option>{/each}
      <option value={TYPE}>Type another name…</option>
    </select>
  {:else}
    <!-- A datalist, so the server's list still helps while typing. -->
    <input
      id="model-{p.id}"
      class="set-input"
      list="models-{p.id}"
      aria-label={label ? undefined : 'Model'}
      bind:value={desk.models[p.id]}
      {placeholder}
      spellcheck="false"
      disabled={desk.busy}
    />
    <datalist id="models-{p.id}">
      {#each p.models as m (m)}<option value={m}></option>{/each}
    </datalist>
  {/if}
</div>
{#if unlistedModel(model, p.models)}<p class="set-hint about">{unlistedModel(model, p.models)}</p>{/if}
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
