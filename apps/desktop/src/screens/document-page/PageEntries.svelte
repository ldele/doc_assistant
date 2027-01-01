<script lang="ts">
  // The entries of a page that can be pressed while a reference list is marked (ADR-077), laid over
  // its picture as `PageMarks` is. One entry is one button, outlined under the pointer or the
  // keyboard's focus; the rest of an entry that runs into the next column is outlined with it.
  // Once read, the area the list was taken from is shaded instead.
  import type { Box } from '../../lib/core/types'
  import { marking, pressEntry } from '../../lib/library/marking.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import PageMarks from './PageMarks.svelte'

  let { page }: { page: number } = $props()

  const spots = $derived(marking.step !== 'review' && marking.entries?.page === page ? marking.entries.spots : [])
  const shaded = $derived(
    marking.tried && marking.step === 'review'
      ? marking.tried.areas.filter((a) => a.page === page).map((a) => a.box)
      : marking.first?.press.page === page
        ? marking.first.boxes
        : [],
  )

  const pct = (share: number): string => `${(share * 100).toFixed(3)}%`
  const at = ([x0, y0, x1, y1]: Box): string =>
    `left:${pct(x0)};top:${pct(y0)};width:${pct(x1 - x0)};height:${pct(y1 - y0)}`
</script>

{#if shaded.length > 0}
  <PageMarks mark={{ page, state: 'marked', areas: shaded, column: null, top: null }} />
{/if}
{#each spots as spot, i (i)}
  <div class="entry">
    <button
      class="spot"
      type="button"
      style={at(spot.boxes[0])}
      aria-label={spot.text}
      onclick={() => void pressEntry(spot)}
      use:tooltip={marking.step === 'first' ? 'The list starts with this entry' : 'The list ends with this entry'}
    ></button>
    {#each spot.boxes.slice(1) as box, b (b)}
      <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
      <div class="spot" style={at(box)} onclick={() => void pressEntry(spot)}></div>
    {/each}
  </div>
{/each}

<style>
  .spot {
    position: absolute;
    padding: 0;
    border: none;
    border-radius: 3px;
    background: transparent;
    cursor: pointer;
  }
  .entry:hover .spot,
  .entry:focus-within .spot {
    outline: 2px solid var(--page-mark-edge);
    outline-offset: 1px;
  }
</style>
