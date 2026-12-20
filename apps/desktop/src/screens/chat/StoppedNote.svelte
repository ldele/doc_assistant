<script lang="ts">
  // Under an answer the reader stopped: that it is a part, and that nothing checked it.
  import { stoppedNote } from '../../lib/chat/turn'

  let { answer }: { answer: string } = $props()
</script>

<p class="stopped muted">{stoppedNote(answer)}</p>

<style>
  .stopped {
    margin: var(--space-2) 0 0;
    font-size: var(--text-sm);
  }
</style>
