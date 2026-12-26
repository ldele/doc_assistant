<script lang="ts">
  // The cited passage, marked on its page's picture (ROADMAP 24). Laid over the picture by a parent
  // that is `position: relative` and holds nothing else: the areas are shares of the page, so they
  // follow it at any size and zoom without being told. The words for it are the parent's
  // (`placeSentence`); this is colour only, and hidden from a screen reader.
  import type { PageMark } from '../../lib/core/types'

  let { mark }: { mark: PageMark } = $props()

  const pct = (share: number): string => `${(share * 100).toFixed(3)}%`
</script>

<div class="marks" aria-hidden="true">
  {#each mark.areas as [x0, y0, x1, y1], i (i)}
    <div style={`left:${pct(x0)};top:${pct(y0)};width:${pct(x1 - x0)};height:${pct(y1 - y0)}`}></div>
  {/each}
</div>

<style>
  /* One layer, multiplied into the picture as a whole: the print keeps its ink, and two areas that
     touch do not darken where they meet. The edge is drawn round the areas together, for the same
     reason. */
  .marks {
    position: absolute;
    inset: 0;
    pointer-events: none;
    mix-blend-mode: multiply;
    filter: drop-shadow(1px 0 0 var(--page-mark-edge)) drop-shadow(-1px 0 0 var(--page-mark-edge))
      drop-shadow(0 1px 0 var(--page-mark-edge)) drop-shadow(0 -1px 0 var(--page-mark-edge));
  }
  .marks div {
    position: absolute;
    background: var(--page-mark);
  }
  /* A forced palette drops backgrounds: the outline is what is left to say where it is. */
  @media (forced-colors: active) {
    .marks div {
      outline: 2px solid Highlight;
    }
  }
</style>
