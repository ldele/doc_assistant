<script lang="ts">
  import type { ClaimView, Decision } from '../../lib/core/types'
  import { adjudicate } from '../../lib/core/api'
  import Icon from '../../shell/Icon.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let { claims }: { claims: ClaimView[] } = $props()

  type Status = 'pending' | 'accepted' | 'rejected' | 'edited' | 'error'
  interface St {
    status: Status
    editing: boolean
    draft: string
    error?: string
  }
  const DEFAULT: St = { status: 'pending', editing: false, draft: '' }

  // Per-claim adjudication state, keyed by claim_id. Mutated only in handlers (never in
  // render), so reads use a defaulting getter.
  let states = $state<Record<string, St>>({})
  const st = (id: string): St => states[id] ?? DEFAULT

  async function decide(c: ClaimView, decision: Decision, edited = ''): Promise<void> {
    try {
      await adjudicate(c.claim_id, decision, edited || undefined)
      states[c.claim_id] = { ...st(c.claim_id), status: decision, editing: false }
    } catch (e) {
      states[c.claim_id] = { ...st(c.claim_id), status: 'error', error: String(e) }
    }
  }

  function startEdit(c: ClaimView): void {
    states[c.claim_id] = { status: 'pending', editing: true, draft: c.text }
  }
  function cancelEdit(c: ClaimView): void {
    states[c.claim_id] = { ...st(c.claim_id), editing: false }
  }

  function doneWord(s: Status): string {
    if (s === 'accepted') return 'accepted'
    if (s === 'rejected') return 'rejected'
    return 'edited'
  }
</script>

{#if claims.length}
  <section class="claims">
    <h3>
      <Icon name="triangle-alert" size={15} />
      {claims.length} claim(s) to review <small>(evidence vs interpretation)</small>
    </h3>
    {#each claims as c (c.claim_id)}
      {@const s = st(c.claim_id)}
      <div class="claim" class:resolved={s.status !== 'pending' && s.status !== 'error'}>
        <div class="claim-text">
          <!-- Test the ONE benign label, not the severe ones: the backend splits "unsupported"
               into "uncited" / "unresolved citation" (KI-37) and may split further, so a new
               severe badge must default to `bad` rather than silently render as `weak`. -->
          <span class="badge {c.badge === 'weakly grounded' ? 'weak' : 'bad'}">{c.badge}</span>
          <span>#{c.n} {c.text}</span>
        </div>
        {#if s.editing}
          <div class="edit">
            <textarea bind:value={s.draft} rows="2"></textarea>
            <div class="actions">
              <button class="ok" onclick={() => decide(c, 'edited', s.draft)} use:tooltip={'Record your rewording of this claim'}>Save</button>
              <button onclick={() => cancelEdit(c)} use:tooltip={'Stop editing; nothing is recorded'}>Cancel</button>
            </div>
          </div>
        {:else if s.status === 'pending'}
          <div class="actions">
            <button class="ok" onclick={() => decide(c, 'accepted')} use:tooltip={'Record that this claim stands as written'}><Icon name="check" size={14} /> Accept</button>
            <button class="no" onclick={() => decide(c, 'rejected')} use:tooltip={'Record that the sources do not support this claim'}><Icon name="x" size={14} /> Reject</button>
            <button onclick={() => startEdit(c)} use:tooltip={'Rewrite this claim, then record your wording'}><Icon name="pencil" size={14} /> Edit</button>
          </div>
        {:else if s.status === 'error'}
          <span class="err"><Icon name="triangle-alert" size={13} /> couldn’t record: {s.error}</span>
        {:else}
          <span class="done">
            {#if s.status === 'accepted'}<Icon name="check" size={13} />{:else if s.status === 'rejected'}<Icon
                name="x"
                size={13}
              />{:else}<Icon name="pencil" size={13} />{/if}
            {doneWord(s.status)}
          </span>
        {/if}
      </div>
    {/each}
  </section>
{/if}

<style>
  .claims {
    margin-top: 0.8rem;
    border-top: 1px solid var(--border);
    padding-top: 0.6rem;
  }
  h3 {
    margin: 0 0 0.5rem;
    font-size: var(--text-lg);
    display: flex;
    align-items: center;
    gap: 0.35rem;
  }
  h3 small {
    color: var(--fg-2);
    font-weight: 400;
  }
  .claim {
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 0.4rem;
    background: var(--surface);
  }
  .claim.resolved {
    opacity: 0.65;
  }
  .claim-text {
    display: flex;
    gap: 0.5rem;
    align-items: baseline;
    font-size: var(--text-md);
  }
  .badge {
    flex: none;
    font-size: var(--text-xs);
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 0.05rem 0.4rem;
    border-radius: 4px;
  }
  .badge.bad {
    background: var(--warn-bg);
    color: var(--warn-fg);
  }
  .badge.weak {
    background: var(--surface-2);
    color: var(--fg-2);
  }
  .actions {
    display: flex;
    gap: 0.4rem;
    margin-top: 0.4rem;
  }
  textarea {
    width: 100%;
    font: inherit;
    padding: 0.3rem;
    border-radius: 6px;
    border: 1px solid var(--field-border);
    background: var(--surface-2);
    color: var(--fg);
  }
  button {
    font: inherit;
    font-size: var(--text-sm);
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    border: 1px solid var(--control-border);
    background: var(--surface-2);
    color: var(--fg);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
  }
  button.ok {
    border-color: var(--ok-border);
    color: var(--ok-fg);
  }
  button.no {
    border-color: var(--warn-border);
    color: var(--warn-fg);
  }
  .done {
    font-size: var(--text-sm);
    color: var(--fg-2);
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
  }
  .err {
    font-size: var(--text-sm);
    color: var(--warn-fg);
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
  }
</style>
