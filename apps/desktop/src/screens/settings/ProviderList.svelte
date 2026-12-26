<script lang="ts">
  // Settings > Provider & model > the providers not in use, grouped by where the text goes (*On this
  // computer*, *Cloud, with your own key*, *Your own server*). A row says who bills and its status;
  // its name opens its settings in place, one row at a time, and its button does the next thing: add
  // a key, set it up, or use it. A new provider takes its row from the payload, its group included,
  // so this list does not change when one is added.
  import type { ProviderReadiness } from '../../lib/core/types/setup'
  import { NEW_SERVER, type ProviderDesk } from '../../lib/settings/providers.svelte'
  import { providerStatusLabel, rowAction, rowFact } from '../../lib/settings/setup'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'
  import ProviderForm from './ProviderForm.svelte'

  let {
    desk,
    groups,
  }: { desk: ProviderDesk; groups: { id: string; label: string; providers: ProviderReadiness[] }[] } = $props()

  function toggle(id: string): void {
    desk.picked = desk.picked === id ? null : id
  }

  async function act(p: ProviderReadiness): Promise<void> {
    if (rowAction(p, desk.models[p.id] ?? '').does === 'open' || desk.picked === p.id) return toggle(p.id)
    // The row leaves the list for the card, so the keyboard follows it there.
    if (await desk.use(p)) {
      const title = document.getElementById('answering-title')
      title?.focus()
      title?.scrollIntoView({ block: 'nearest' })
    }
  }
</script>

{#snippet head(id: string, name: string, fact: string, status: string, tone: string, button: string, hover: string, press: () => void)}
  <div class="row" class:open={desk.picked === id}>
    <button class="name" type="button" aria-expanded={desk.picked === id} onclick={() => toggle(id)} use:tooltip={desk.picked === id ? 'Close these settings' : 'Show these settings here'}>
      <Icon name={desk.picked === id ? 'chevron-down' : 'chevron-right'} size={14} />
      {name}
    </button>
    <span class="fact">{fact}</span>
    <span class="status {tone}">{status}</span>
    <button class="btn" type="button" disabled={desk.busy} onclick={press} aria-label={`${button}: ${name}`} use:tooltip={hover}>{button}</button>
  </div>
{/snippet}

<div data-set="providers">
  {#each groups as group (group.id)}
    <h4 class="set-head">{group.label}</h4>
    {#if group.id === 'cloud'}
      <p class="set-hint sent">Your questions and the passages found for them are sent to the provider you use.</p>
    {/if}
    {#each group.providers as p (p.id)}
      {@const next = rowAction(p, desk.models[p.id] ?? '')}
      {@const open = desk.picked === p.id}
      {@render head(
        p.id, p.name, rowFact(p), providerStatusLabel(p, desk.probing),
        p.key_status === 'refused' ? 'down' : p.ready ? 'ok' : '',
        open ? 'Close' : next.label, open ? 'Close these settings' : next.hover, () => void act(p),
      )}
      {#if open}
        <div class="in"><ProviderForm {desk} {p} /></div>
      {:else if desk.notes[p.id] && desk.notes[p.id]?.kind !== 'ok'}
        <p class="set-err" role="alert">{desk.notes[p.id]?.text}</p>
      {/if}
    {/each}
    {#if group.id === 'server'}
      {@render head(
        NEW_SERVER, 'Another server', 'A lab machine or a local model runner', '', '',
        desk.picked === NEW_SERVER ? 'Close' : 'Add',
        desk.picked === NEW_SERVER ? 'Close these settings' : 'Set up a server that speaks the OpenAI format',
        () => toggle(NEW_SERVER),
      )}
      {#if desk.picked === NEW_SERVER}<div class="in"><ProviderForm {desk} p={null} /></div>{/if}
    {/if}
  {/each}
</div>

<style>
  .row {
    display: grid;
    grid-template-columns: 10rem minmax(0, 1fr) 6.5rem 7.5rem;
    align-items: center;
    gap: var(--space-3);
    min-height: 2.9rem;
    border-top: 1px solid var(--border);
    font-size: var(--text-md);
  }
  .set-head {
    margin-top: var(--space-5);
  }
  .sent {
    margin-bottom: var(--space-2);
  }
  .name {
    display: flex;
    align-items: center;
    gap: var(--space-1);
    min-width: 0;
    min-height: 24px;
    padding: 0;
    border: none;
    background: none;
    font: inherit;
    text-align: left;
    color: var(--fg);
    cursor: pointer;
  }
  .name:hover {
    color: var(--accent);
  }
  .open .name {
    font-weight: 600;
  }
  .fact,
  .status {
    color: var(--fg-2);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
  }
  .status.ok {
    color: var(--ok-fg);
  }
  .status.down {
    color: var(--danger);
  }
  .row .btn {
    justify-self: end;
  }
  .in {
    margin-bottom: var(--space-3);
    padding: var(--space-3) var(--space-4) var(--space-4);
    border-radius: 10px;
    background: var(--surface-2);
  }
  /* Narrow: the name and its button on one line, the fact and the status under them. */
  @container settings (max-width: 44rem) {
    .row {
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 0 var(--space-3);
      padding: var(--space-2) 0;
    }
    .row .btn {
      grid-area: 1 / 2 / 3 / 3;
    }
    .status {
      grid-row: 3;
    }
  }
</style>
