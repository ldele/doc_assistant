<script lang="ts">
  // Under an answer the reader stopped: that it is a part, and that nothing checked it.
  import { stoppedNote } from '../../lib/chat/turn'
  import AnswerNote from './AnswerNote.svelte'

  let { answer, billed = false }: { answer: string; billed?: boolean } = $props()
</script>

<AnswerNote text={stoppedNote(answer, billed)} />
