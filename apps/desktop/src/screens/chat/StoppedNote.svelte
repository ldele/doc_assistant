<script lang="ts">
  // Under an answer the reader stopped: that it is a part, and that nothing checked it.
  import { stoppedNote } from '../../lib/chat/turn'

  let { answer, billed = false }: { answer: string; billed?: boolean } = $props()
</script>

<p class="stopped muted">{stoppedNote(answer, billed)}</p>

<style>
  .stopped {
    margin: var(--space-2) 0 0;
    font-size: var(--text-sm);
  }
</style>
