<script lang="ts">
  // What a re-run did, part by part (ROADMAP 121): a skip has a reason, and this is where it is
  // said. Opened from the document page and from the re-run's row on the indexing screen, both
  // through `openRerunReport`; App mounts it, above whatever opened it.
  import Dialog from '../../shell/Dialog.svelte'
  import { whenIs } from '../../lib/library/extractionRecord'
  import { outcomeWord } from '../../lib/library/reingest'
  import type { RerunReportView } from '../../lib/library/reingest.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let { report, onClose }: { report: RerunReportView; onClose: () => void } = $props()
</script>

<Dialog labelledby="rerun-report-title" width="36rem" {onClose}>
  <h2 class="dialog-title" id="rerun-report-title">Re-run report</h2>
  <p class="doc">{report.name}</p>
  {#if report.finishedAt}<p class="ended">Finished {whenIs(report.finishedAt)}.</p>{/if}
  <dl>
    {#each report.outcomes as o (o.part)}
      <dt>{o.label}</dt>
      <dd class:skipped={o.status === 'skipped'} class:failed={o.status === 'error'}>
        <strong>{outcomeWord(o.status)}</strong>: {o.detail}
      </dd>
    {/each}
  </dl>
  <div class="foot">
    <button class="btn btn-primary" onclick={onClose} type="button" use:tooltip={'Close this report'}>Close</button>
  </div>
</Dialog>

<style>
  .doc {
    margin: 0;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .ended {
    margin: 0;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  dl {
    display: grid;
    grid-template-columns: minmax(5.5rem, auto) 1fr;
    gap: 0.35rem var(--space-3);
    margin: 0;
    font-size: var(--text-sm);
  }
  dt {
    color: var(--fg-2);
  }
  dd {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .skipped {
    color: var(--warn-fg);
  }
  .failed {
    color: var(--danger);
  }
  .foot {
    display: flex;
    justify-content: flex-end;
  }
</style>
