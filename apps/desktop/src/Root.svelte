<script lang="ts">
  // The app inside one boundary (KI-99): an error while it is drawn, at start-up or later, shows
  // what failed and a way to load the window again. An error in a click or a request is not
  // caught here: the screen that made it says so. Errors before this file runs are boot.js's.
  import App from './App.svelte'
  import WindowFailed from './shell/WindowFailed.svelte'
</script>

<svelte:boundary onerror={(e) => console.error('the window could not be drawn', e)}>
  <App />
  {#snippet failed(error)}
    <WindowFailed {error} />
  {/snippet}
</svelte:boundary>
