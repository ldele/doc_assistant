<script lang="ts">
  // The one box on a paper's page (ROADMAP 127, docs/wireframes/needs-a-look.md S3): only when a
  // person has to look, with what it changes in an answer. The same findings, buttons and *It's
  // fine* as the Library's *Needs a look* list, so what is settled in one is settled in the other.
  // What is wrong with its title, authors or year is on the *Metadata* block, beside the value.
  import { lookKey, LOOK_BUTTONS } from '../../lib/library/needsALook'
  import { looks, sayFine, settleBy } from '../../lib/library/needsALook.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  let { docId, name }: { docId: string; name: string } = $props()

  const findings = $derived((looks.documents.find((d) => d.document_id === docId)?.findings ?? []).filter((f) => f.kind !== 'details'))
</script>

{#each findings as f (f.kind)}
  {@const fine = looks.fine.has(lookKey(docId, f))}
  <div class="look" class:fine role="note">
    {#if fine}
      <p>Marked as fine.</p>
      <button class="btn" type="button" onclick={() => void sayFine(docId, f, false)} use:tooltip={'Put it back on the list of what needs a look'}>Undo</button>
    {:else}
      <p><Icon name="triangle-alert" size={14} /> <span>{f.text} {f.effect}</span></p>
      <span class="look-acts">
        <button class="btn" type="button" onclick={() => void settleBy(docId, name, f, () => {})} use:tooltip={LOOK_BUTTONS[f.action].tip}>{LOOK_BUTTONS[f.action].label}</button>
        <button class="btn" type="button" onclick={() => void sayFine(docId, f, true)} use:tooltip={'Do not say this again, unless something else is found'}>It’s fine</button>
      </span>
    {/if}
  </div>
{/each}

<style>
  .look {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.3rem var(--space-3);
    margin-top: var(--space-2);
    padding: 0.4rem 0.75rem;
    border: 1px solid var(--warn-border);
    border-radius: 10px;
    background: var(--warn-bg);
  }
  .look.fine {
    border-color: var(--border);
    background: var(--surface);
  }
  p {
    flex: 1 1 16rem;
    display: flex;
    gap: 0.4rem;
    align-items: baseline;
    margin: 0;
    font-size: var(--text-sm);
    line-height: 1.45;
    overflow-wrap: anywhere;
  }
</style>
