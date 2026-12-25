<script lang="ts">
  // One plain line under an answer about the answer itself: that it was stopped, or that it holds
  // nothing but its citations.
  let { text }: { text: string } = $props()
</script>

<p class="note muted">{text}</p>

<style>
  .note {
    margin: var(--space-2) 0 0;
    font-size: var(--text-sm);
  }
</style>
