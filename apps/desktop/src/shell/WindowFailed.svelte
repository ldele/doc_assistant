<script lang="ts">
  // What the window shows when drawing it failed (KI-99): until this, an error while the app was
  // being put on screen left it blank, with nothing to read and nothing to press.
  import { tooltip } from '../lib/shell/tooltip'

  let { error }: { error: unknown } = $props()

  const what = $derived(error instanceof Error ? error.message : String(error))
  const details = $derived(error instanceof Error ? (error.stack ?? what) : what)
  let copied = $state(false)

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(details)
      copied = true
    } catch {
      // The message is on screen and can be selected.
    }
  }
</script>

<main class="failed" role="alert">
  <h1>This window could not be drawn</h1>
  <p>Your library is not affected. Loading the window again is often enough.</p>
  <p class="what">{what}</p>
  <div class="acts">
    <button class="btn btn-primary" type="button" onclick={() => window.location.reload()} use:tooltip={'Load this window again'}>Load again</button>
    <button class="btn" type="button" onclick={() => void copy()} use:tooltip={'Copy the error, to send to whoever helps you'}>{copied ? 'Copied' : 'Copy details'}</button>
  </div>
</main>

<style>
  .failed {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: var(--space-3);
    max-width: 36rem;
    margin: 0 auto;
    padding: var(--space-3);
  }
  h1 {
    margin: 0;
    font-size: var(--text-title);
  }
  p {
    margin: 0;
    line-height: 1.55;
  }
  .what {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    color: var(--danger);
    overflow-wrap: anywhere;
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-2);
  }
</style>
