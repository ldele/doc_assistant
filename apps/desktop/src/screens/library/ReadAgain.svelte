<script lang="ts">
  // One offer for the whole library after an update (ROADMAP 127, docs/wireframes/needs-a-look.md S1):
  // papers an older version read lack what indexing reads now. Nothing is wrong with them, so no
  // paper's own page says it. Above the documents until *Not now*; always in the Summary.
  import { olderDetail, olderTitle } from '../../lib/library/needsALook'
  import { looks, olderNotNow, readOlder } from '../../lib/library/needsALook.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let { canPutAway = false }: { canPutAway?: boolean } = $props()
</script>

<section class="offer" aria-label="Papers read by an older version">
  <strong>{olderTitle(looks.older)}</strong>
  <p class="muted">{olderDetail(looks.older)}</p>
  <div class="acts">
    <button class="btn btn-primary" disabled={looks.asking} onclick={() => void readOlder()} type="button" use:tooltip={'Put them at the end of the indexing list; the status bar follows it'}>
      {looks.older === 1 ? 'Read it again' : 'Read them again'}
    </button>
    {#if canPutAway}
      <button class="btn" onclick={olderNotNow} type="button" use:tooltip={'Put this away until the next version; the Summary keeps it'}>Not now</button>
    {/if}
  </div>
  {#if looks.error}<p class="error" role="alert">{looks.error}</p>{/if}
</section>

<style>
  .offer {
    max-width: 62rem;
    margin: var(--space-3) 0;
    padding: 0.7rem 0.95rem;
    border: 1px solid var(--accent);
    border-radius: 10px;
    background: var(--surface);
  }
  .offer p {
    margin: 0.2rem 0 var(--space-2);
    font-size: var(--text-sm);
    line-height: 1.45;
    max-width: var(--measure);
  }
  .acts {
    display: flex;
    gap: var(--space-2);
  }
  .error {
    color: var(--danger);
  }
</style>
