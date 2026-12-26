<script lang="ts">
  // Settings > Provider & model > *Answering with*, the top of the page: the model in use, which can
  // be changed here, its provider and status, where the text goes and who bills, then what that
  // provider still needs or has set. Draws `answeringWith()`'s reading of `/api/setup` (ADR-034: a
  // verdict, not one formed here).
  import type { ProviderReadiness } from '../../lib/core/types/setup'
  import type { ProviderDesk } from '../../lib/settings/providers.svelte'
  import type { AnsweringWith } from '../../lib/settings/setup'
  import { tooltip } from '../../lib/shell/tooltip'
  import ModelChoice from './ModelChoice.svelte'
  import ProviderForm from './ProviderForm.svelte'

  let { desk, now, p }: { desk: ProviderDesk; now: AnsweringWith; p: ProviderReadiness | null } = $props()

  const model = $derived((p && desk.models[p.id]?.trim()) || '')
  // A model picked but not in use yet: the one thing this card then asks.
  const changed = $derived(model !== '' && model !== desk.setup?.active_model)
</script>

<section data-set="answering" aria-labelledby="answering-title">
  <h4 class="set-head" id="answering-title" tabindex="-1">Answering with</h4>
  <div class="now">
    {#if p && p.configured}
      <ModelChoice {desk} {p} />
      <span class="on">on {now.provider}</span>
    {:else}
      <strong>{now.provider}</strong>
    {/if}
    <span class="status {now.tone}">{now.status}</span>
    {#if p && changed}
      <button class="btn btn-primary" type="button" onclick={() => desk.use(p)} disabled={desk.busy} use:tooltip={'Answer your questions with this model from now on'}>Use this model</button>
    {/if}
    {#if p?.reach === 'this_computer'}
      <button class="btn check" type="button" onclick={() => desk.refresh()} disabled={desk.busy || desk.probing} use:tooltip={'Ask the server whether it answers, and which models it has'}>Check now</button>
    {/if}
  </div>
  <p class="set-hint">{now.line}{#if now.billing}{' '}{now.billing}.{/if}</p>
  {#if p}
    {#key p.id}<ProviderForm {desk} {p} inCard />{/key}
  {/if}
</section>

<style>
  .now {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2) var(--space-3);
    margin-bottom: var(--space-2);
    font-size: var(--text-md);
  }
  .now + .set-hint {
    margin-bottom: var(--space-2);
  }
  .status {
    color: var(--fg-2);
  }
  .status.ok {
    color: var(--ok-fg);
  }
  .status.down {
    color: var(--danger);
  }
  .check {
    margin-left: auto;
  }
</style>
