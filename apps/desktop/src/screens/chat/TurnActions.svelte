<script lang="ts">
  // Under the last question of the live chat: ask it again, or put it back in the box to change it.
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  interface Props {
    /** The turn left nothing behind, so asking again takes its place. */
    replaces: boolean
    /** The question box already holds words, which *Edit question* would lose. */
    boxFull: boolean
    onResend: () => void
    onEdit: () => void
  }
  let { replaces, boxFull, onResend, onEdit }: Props = $props()
</script>

<div class="again">
  <button class="btn btn-quiet" type="button" onclick={onResend} use:tooltip={replaces ? 'Ask this question again' : 'Ask this question again; this answer stays above'}><Icon name="rotate-ccw" size={14} /> Resend</button>
  <button class="btn btn-quiet" type="button" disabled={boxFull} onclick={onEdit} use:tooltip={boxFull ? 'Send or clear the question in the box first' : 'Put this question back in the box to change it'}><Icon name="pencil" size={14} /> Edit question</button>
</div>

<style>
  .again {
    display: flex;
    gap: var(--space-1);
    margin-top: var(--space-2);
    /* The words line up with the answer's, not the buttons' edges. */
    margin-left: calc(-1 * var(--space-3));
  }
</style>
