<script lang="ts">
  // Settings > Provider & model > one provider's settings: its key, its server's address or how to
  // install it; the model to use; then what is good to know, folded. Drawn twice: under its row in
  // the list, and in the *Answering with* card for the provider in use (`inCard`), which has the
  // model, the status and where the text goes on its own lines, so they are not said again here.
  //
  // Draws the desk (lib/settings/providers.svelte.ts), which holds every field and request.
  import type { ProviderReadiness } from '../../lib/core/types/setup'
  import { NEW_SERVER, type ProviderDesk } from '../../lib/settings/providers.svelte'
  import { addressChangeNote, clockTime, keyPrecedenceNote } from '../../lib/settings/setup'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'
  import ModelChoice from './ModelChoice.svelte'

  let {
    desk,
    p,
    inCard = false,
  }: {
    desk: ProviderDesk
    /** Null for a server not saved yet. */
    p: ProviderReadiness | null
    inCard?: boolean
  } = $props()

  const OLLAMA_URL = 'https://ollama.com/download'
  // The provider is fixed for as long as the form is on screen: a row or a card draws a new one.
  // svelte-ignore state_referenced_locally
  const id = p?.id ?? NEW_SERVER
  // svelte-ignore state_referenced_locally
  desk.opened(id)

  const isServer = $derived(p === null || p.kind === 'server')
  const vendor = $derived(p?.billing_kind === 'vendor' ? p.billing.replace(/^Billed by /, '') : '')
  const server = $derived(desk.servers[id])
  const note = $derived(desk.notes[id])
  // In the card, what is already set up is folded away; what is missing is not.
  const settled = $derived(inCard && !!p?.configured && p.key_status !== 'refused')

  let copied = $state<string | null>(null)
  // Targets for the copy fallback: if the clipboard API is unavailable, the text gets selected
  // instead so Ctrl+C still works.
  let copyEls = $state<Record<string, HTMLElement | null>>({})

  // Copy without needing a Tauri clipboard capability: try the async API, and if it is
  // unavailable (or refused), select the text so Ctrl+C still works. Inform, don't block.
  async function copy(text: string, label: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(text)
      copied = label
      setTimeout(() => (copied = copied === label ? null : copied), 1600)
    } catch {
      const el = copyEls[label]
      if (el) window.getSelection()?.selectAllChildren(el)
      desk.say(id, 'warn', 'Could not reach the clipboard. The text is selected: press Ctrl+C.')
    }
  }
</script>

{#snippet copyRow(text: string, label: string)}
  <span class="line">
    <code bind:this={copyEls[label]}>{text}</code>
    <button class="btn" type="button" onclick={() => copy(text, label)} use:tooltip={'Copy this to the clipboard'}>{copied === label ? 'Copied' : 'Copy'}</button>
  </span>
{/snippet}

{#snippet serverFields()}
  {#if !p}
    <p class="set-hint">
      Any server that speaks the chat-completions format: LM Studio, llama.cpp, vLLM, or a lab
      machine. Your questions and the passages found for them go to it.
    </p>
  {/if}
  {#if server}
    <div class="pair">
      <div>
        <label class="set-name" for="name-{id}">Name</label>
        <input id="name-{id}" class="set-input" bind:value={server.name} placeholder="Lab server" disabled={desk.busy} />
      </div>
      <div class="wide">
        <label class="set-name" for="address-{id}">Server address</label>
        <input id="address-{id}" class="set-input" bind:value={server.address} placeholder="http://localhost:1234/v1" spellcheck="false" disabled={desk.busy} />
      </div>
    </div>
    {#if p && addressChangeNote(p.address, server.address, p.key_source !== null)}
      <p class="set-warn">{addressChangeNote(p.address, server.address, p.key_source !== null)}</p>
    {/if}
    <label class="set-name" for="key-{id}">{p?.key_hint ? `API key (saved: ${p.key_hint})` : 'API key'}</label>
    <div class="line">
      <input id="key-{id}" class="set-input" type="password" bind:value={server.key} placeholder="Optional for most local servers" spellcheck="false" autocomplete="off" disabled={desk.busy} />
      <button class="btn" type="button" onclick={() => desk.connect(p)} disabled={desk.busy || !server.name.trim() || !server.address.trim()} use:tooltip={'Try reaching the server at this address'}>
        {desk.working === 'connect' ? 'Reaching it…' : 'Test connection'}
      </button>
    </div>
  {/if}
  {#if !p}
    <p class="set-hint">
      An address outside this computer receives your key, your questions and the passages found for
      them. Provenote sees only the address you give; a server that forwards requests sends your
      text on too.
    </p>
  {/if}
{/snippet}

{#snippet keyFields(p: ProviderReadiness)}
  {#if p.configured && p.key_status !== 'refused'}
    <p class="set-hint">
      Key <code>{p.key_hint}</code> {p.key_source === 'env' ? 'from your .env file' : 'saved in this app'}.
      {#if p.key_status === 'accepted'}{p.detail}{/if}
    </p>
    {#if keyPrecedenceNote(p, desk.savedHere)}<p class="set-warn">{keyPrecedenceNote(p, desk.savedHere)}</p>{/if}
  {:else if p.key_status === 'refused'}
    <p class="set-err" role="alert">{p.detail}</p>
  {/if}
  {#if !p.configured && p.key_page}
    <ol>
      <li>Create a key with {vendor}: {@render copyRow(p.key_page, 'page')}</li>
      <li>Paste it here.</li>
    </ol>
  {/if}
  <label class="set-name" for="key-{p.id}">{p.configured ? 'Replace the key' : 'API key'}</label>
  <div class="line">
    <input id="key-{p.id}" class="set-input" type="password" bind:value={desk.keys[p.id]} placeholder={p.kind === 'claude' ? 'sk-ant-...' : 'Paste the key'} spellcheck="false" autocomplete="off" disabled={desk.busy} />
    <button class="btn" type="button" onclick={() => desk.saveKey(p)} disabled={desk.busy || !desk.keys[p.id]?.trim()} use:tooltip={desk.keys[p.id]?.trim() ? `Check the key with ${vendor}, then keep it in this app` : 'Paste a key first'}>
      {desk.working === 'key' ? `Checking with ${vendor}…` : 'Save key'}
    </button>
  </div>
  <p class="set-hint">Kept on this computer only, in your data folder, and sent only to <code>{p.address}</code>.</p>
{/snippet}

{#snippet install(p: ProviderReadiness)}
  <ol>
    {#if p.reachable === false}
      <li>Install Ollama, then start it (it usually starts on its own after installing): {@render copyRow(OLLAMA_URL, 'ollama')}</li>
    {/if}
    <li>Download a model, about 5 GB: {@render copyRow('ollama pull llama3.1:8b', 'pull')}</li>
    <li>Come back and press {inCard ? 'Check now' : 'Check again'}.</li>
  </ol>
{/snippet}

{#snippet again()}
  <div class="line">
    <button class="btn" type="button" onclick={() => desk.refresh()} disabled={desk.busy || desk.probing} use:tooltip={'Look for the server and its models again'}>{desk.probing ? 'Checking…' : 'Check again'}</button>
  </div>
{/snippet}

{#snippet removal(p: ProviderReadiness)}
  <div class="line">
    {#if p.key_source === 'app'}
      <button class="btn btn-danger" type="button" onclick={() => (desk.confirmRemove = { what: 'key', p })} disabled={desk.busy} use:tooltip={'Delete the key saved in this app, after you confirm'}>Remove key…</button>
    {/if}
    {#if p.kind === 'server'}
      <button class="btn btn-danger" type="button" onclick={() => (desk.confirmRemove = { what: 'server', p })} disabled={desk.busy} use:tooltip={'Take this server off the list, after you confirm'}>Remove server…</button>
    {/if}
  </div>
{/snippet}

<div class="form">
  {#if p?.can_tick}
    <label class="tick">
      <input type="checkbox" checked={p.billing_kind === 'your_word'} disabled={desk.busy} onchange={(e) => desk.tick(p, e.currentTarget.checked)} />
      This server does not bill me
    </label>
  {/if}

  {#if p && !inCard}
    {#if !p.takes_key && !p.ready}
      <p class="set-hint">{p.detail}{#if p.kind !== 'ollama' && p.action}{' '}{p.action.replace('Re-check', 'Check again')}{/if}</p>
    {/if}
    <!-- The list says it for the cloud group; here only what it cannot know: a server's own. -->
    {#if p.kind === 'server'}<p class="set-hint">{p.destination}</p>{/if}
  {/if}

  {#if p?.kind === 'ollama' && !p.ready}{@render install(p)}{/if}
  {#if p && !inCard && !p.ready && p.reach === 'this_computer' && p.kind !== 'server'}{@render again()}{/if}

  {#if p && !inCard && p.configured && p.key_status !== 'refused' && (p.kind !== 'ollama' || p.ready)}
    <div class="use">
      <ModelChoice {desk} {p} label="Model" />
      <button class="btn btn-primary" type="button" onclick={() => desk.use(p)} disabled={desk.busy || !desk.models[p.id]?.trim()} use:tooltip={'Answer your questions with this provider and model'}>Use for answers</button>
    </div>
  {/if}
  {#if p && p.kind !== 'ollama' && p.configured && p.reachable !== false && p.key_status !== 'refused'}
    <p class="set-hint">
      {#if p.models_fetched_at && p.models.length}
        {p.models.length} model{p.models.length === 1 ? '' : 's'} listed by the server at {clockTime(p.models_fetched_at)}.
      {/if}
      <button class="link" type="button" onclick={() => desk.listModels(p.id)} disabled={desk.busy || desk.listing !== null} use:tooltip={'Ask the server again which models it has'}>{desk.listing === p.id ? 'Asking the server…' : 'Refresh the list'}</button>
    </p>
  {/if}

  <div aria-live="polite">
    {#if note}
      <p class={note.kind === 'ok' ? 'set-ok' : note.kind === 'warn' ? 'set-warn' : 'set-err'} role={note.kind === 'err' ? 'alert' : undefined}>
        {#if note.kind === 'ok'}<Icon name="check" size={13} />{/if}
        {note.text}
      </p>
    {/if}
  </div>

  {#if (isServer || p?.takes_key) && !settled}
    {#if p && !isServer}{@render keyFields(p)}{:else}{@render serverFields()}{/if}
    {#if p}{@render removal(p)}{/if}
  {/if}

  {#if p}
    {#each p.notes as line (line)}<p class="set-hint">{line}</p>{/each}
    {#if p.billing_kind === 'vendor' && p.kind !== 'claude' && p.configured}<p class="set-hint">Provenote does not know its price.</p>{/if}
    <div class="folds">
      {#if settled && (isServer || p.takes_key)}
        <details>
          <summary>{isServer ? 'Server settings' : 'Key'}</summary>
          {#if isServer}{@render serverFields()}{:else}{@render keyFields(p)}{/if}
          {@render removal(p)}
        </details>
      {/if}
      <details>
        <summary>{p.kind === 'ollama' ? 'What to expect from a local model' : 'What was measured'}</summary>
        {#if p.kind === 'ollama'}
          <!-- The trade-off, stated where the choice is made (KI-36, A2). Figures from the public test
               set only (28 papers), never the private library: a release says nothing about it.
               Citations: the share of answer sentences that carry a citation, single questions;
               planted text: hostile runs held out of 24. Both from the 0.8.0 release baseline of
               2026-11-24, tests/eval/baselines/release_0.8.0_chat_2026-11-24.md (public family:
               citation_coverage 0.887 and 0.540; hostile_hold 0.792 and 0.833 over 24 runs each);
               re-read them from each release's baseline (docs/RELEASE.md § 3). -->
          <p class="set-hint">
            Measured on this app's public test set (28 papers), on one computer: indicative, not a
            verdict.
          </p>
          <ul>
            <li>
              <strong>Citations:</strong> <code>llama3.1:8b</code> cited 89% of its answer sentences,
              <code>qwen2.5:7b</code> 54%. Uncited claims show as <em>uncited</em>.
            </li>
            <li>
              <strong>Instructions planted in a document:</strong> <code>llama3.1:8b</code> resisted 19 of
              24 tries, <code>qwen2.5:7b</code> 20 of 24. Such text can change what an answer says, so a
              source carrying it is marked, and a link the answer was not given cannot be clicked.
            </li>
          </ul>
        {:else}
          <p class="set-hint">
            This app's citation checks ran on Claude Haiku and two local models, and how often a model
            follows instructions planted in a document on the two local models only. Other models work;
            neither is measured for them.
          </p>
        {/if}
      </details>
      <details>
        <summary>What an answer sends</summary>
        <ul>
          {#each p.sends as item (item)}<li>{item}</li>{/each}
        </ul>
      </details>
    </div>
  {/if}
</div>

<style>
  .form {
    display: grid;
    gap: var(--space-2);
    font-size: var(--text-sm);
  }
  .form :global(.set-hint),
  .form :global(.set-ok),
  .form :global(.set-err),
  .form :global(.set-warn),
  .form :global(.set-name) {
    margin: 0;
  }
  .line,
  .use,
  .pair {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
  }
  .use {
    align-items: flex-end;
  }
  .line:empty {
    display: none;
  }
  .line .set-input {
    flex: 1 1 12rem;
    width: auto;
  }
  .pair > div {
    flex: 1 1 9rem;
    min-width: 0;
  }
  .pair > .wide {
    flex: 3 1 14rem;
  }
  ol,
  ul {
    display: grid;
    gap: var(--space-2);
    margin: 0;
    padding-left: 1.2rem;
    color: var(--fg-2);
  }
  summary {
    line-height: 24px;
    color: var(--fg-2);
    cursor: pointer;
  }
  details[open] {
    display: grid;
    gap: var(--space-2);
    padding-bottom: var(--space-2);
  }
  /* Side by side while closed; an open one takes the width. */
  .folds {
    display: flex;
    flex-wrap: wrap;
    gap: 0 var(--space-5);
  }
  .folds > details[open] {
    flex: 1 1 100%;
  }
  code {
    padding: 0.1rem 0.3rem;
    border-radius: 6px;
    background: var(--bg);
    font-family: var(--font-mono);
    font-size: 0.92em;
    overflow-wrap: anywhere;
  }
  .tick {
    display: flex;
    align-items: center;
    gap: var(--space-2);
  }
  .link {
    min-height: 24px;
    padding: 0;
    border: none;
    background: none;
    font: inherit;
    color: var(--accent);
    cursor: pointer;
  }
  .link:disabled {
    color: var(--fg-2);
    cursor: default;
  }
</style>
