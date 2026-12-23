<script lang="ts">
  // Settings > Provider & model: the model that answers, then the other providers, grouped by where
  // the text goes, each opening in place. ADR-034, amended 2026-11-01: Getting started holds no
  // form, so the keys and the Ollama probe live here. ADR-060: every provider but Claude and Ollama
  // is a preset or a server of your own, on one form. The layout is the user's choice of a drawing
  // (2026-12-23): it was a card, a list of boxes and one form beside it, which said the same three times.
  //
  // This file makes the desk (lib/settings/providers.svelte.ts: the state and the requests) and lays
  // out `AnsweringWith` (the provider in use) and `ProviderList` (the others); both draw a
  // provider's settings with `ProviderForm`.
  import { untrack } from 'svelte'
  import { engineAnswers, shell } from '../../lib/shell/shell.svelte'
  import { waitingLine } from '../../lib/shell/startup'
  import { answeringWith, providerGroups } from '../../lib/settings/setup'
  import { ProviderDesk } from '../../lib/settings/providers.svelte'
  import ConfirmDialog from '../../shell/ConfirmDialog.svelte'
  import AnsweringWith from './AnsweringWith.svelte'
  import ProviderList from './ProviderList.svelte'

  let { onProviderChanged }: { onProviderChanged: () => void } = $props()

  const desk = new ProviderDesk(() => onProviderChanged())
  const setup = $derived(desk.setup)
  const now = $derived(setup ? answeringWith(setup, desk.probing) : null)
  const groups = $derived(setup ? providerGroups(setup.providers, setup.active_provider) : [])

  void desk.refresh()

  // Opened before the engine answered, the first read failed; read again once it does.
  $effect(() => {
    if (engineAnswers()) untrack(() => void (desk.setup === null && !desk.probing && desk.refresh()))
  })

  // A probe started elsewhere (the status bar's *Check now*, the window coming back to the front)
  // writes `shell.setup`; the card follows it, so Settings does not keep an older verdict than the
  // bar (0.8.0 walk, item 12). Not while this page's own probe is out: its answer comes next.
  $effect(() => {
    const latest = shell.setup
    if (latest && !untrack(() => desk.probing)) untrack(() => desk.show(latest))
  })
</script>

{#if !setup && !engineAnswers()}
  <p class="muted" role="status">{waitingLine(null)}</p>
{:else if desk.loadError}
  <p class="set-err" role="alert">Couldn't read the setup state: {desk.loadError}</p>
{:else if !setup || !now}
  <p class="muted">Checking…</p>
{:else}
  <AnsweringWith {desk} {now} p={desk.active} />
  <ProviderList {desk} {groups} />
{/if}

{#if desk.confirmRemove}
  {@const { what, p } = desk.confirmRemove}
  <ConfirmDialog
    title={what === 'key' ? `Remove the key for ${p.name}?` : `Remove the server ${p.name}?`}
    body={what === 'key'
      ? `Provenote forgets the key it saved for ${p.name}. A key in your .env file is not touched, and you can paste a key again at any time.`
      : `Provenote forgets ${p.name} and its address. The server itself is not touched, and you can add it again at any time.`}
    confirmLabel={what === 'key' ? 'Remove key' : 'Remove server'}
    confirmIcon={null}
    busy={desk.busy}
    onConfirm={async () => {
      await desk.remove(what, p)
      desk.confirmRemove = null
    }}
    onClose={() => (desk.confirmRemove = null)}
  />
{/if}
