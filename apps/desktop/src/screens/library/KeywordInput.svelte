<script lang="ts">
  // The box a keyword is typed in (ADR-078), on a document's page and in *Add a keyword*. While
  // typing it offers the words other papers already have, so that one subject does not end up under
  // two spellings. *Enter* takes what is typed, as it is typed; the arrows or a press take an offer.
  import { suggestWords, wordKey, type KnownWord } from '../../lib/library/keywordEdits'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'

  interface Props {
    value: string
    known: KnownWord[]
    /** Words not to offer, by their key: the ones this paper has already. */
    except?: ReadonlySet<string>
    /** How the papers of an offer are counted: "on 2 other papers" on a page that is one of them. */
    other?: boolean
    /** The list lies over what follows the box rather than pushing it down. */
    floating?: boolean
    /** Also list what is typed, as a new word to add. */
    offerNew?: boolean
    placeholder: string
    /** An offer was taken. */
    onPick: (word: string) => void
    onEnter: () => void
    /** *Esc* with no list open; left out, the key goes on to the dialog around the box. */
    onLeave?: () => void
  }
  let {
    value = $bindable(), known, except, other = false, floating = false, offerNew = false,
    placeholder, onPick, onEnter, onLeave,
  }: Props = $props()

  const uid = $props.id()
  let input = $state<HTMLInputElement | null>(null)
  let at = $state(-1)
  let closed = $state(false)

  const offers = $derived(suggestWords(known, value, except))
  const typed = $derived(value.trim().replace(/\s+/g, ' '))
  const isNew = $derived(
    offerNew && typed !== '' && !except?.has(wordKey(typed)) && !known.some((w) => w.key === wordKey(typed)),
  )
  const rows = $derived([
    ...offers.map((w) => ({ word: w.word, note: w.papers === 0 ? '' : papers(w.papers), fresh: false })),
    ...(isNew ? [{ word: typed, note: '', fresh: true }] : []),
  ])
  const open = $derived(!closed && rows.length > 0)

  function papers(n: number): string {
    return `on ${n.toLocaleString('en-US')} ${other ? 'other ' : ''}${n === 1 ? 'paper' : 'papers'}`
  }

  export function focus(): void {
    input?.focus()
  }

  function pick(word: string): void {
    closed = true
    at = -1
    onPick(word)
    input?.focus()
  }

  function onKey(e: KeyboardEvent): void {
    if (e.isComposing) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (rows.length === 0) return
      e.preventDefault()
      closed = false
      const step = e.key === 'ArrowDown' ? 1 : -1
      at = at + step >= rows.length ? -1 : at + step < -1 ? rows.length - 1 : at + step
    } else if (e.key === 'Enter') {
      e.preventDefault()
      if (open && at >= 0) pick(rows[at].word)
      else onEnter()
    } else if (e.key === 'Escape' && (open || onLeave)) {
      e.preventDefault()
      e.stopPropagation()
      if (open) closed = true
      else onLeave?.()
      at = -1
    }
  }
</script>

<div class="kwinput">
  <input
    bind:this={input}
    bind:value
    oninput={() => {
      closed = false
      at = -1
    }}
    onkeydown={onKey}
    onblur={() => (closed = true)}
    {placeholder}
    aria-label={placeholder}
    role="combobox"
    aria-expanded={open}
    aria-controls="{uid}-list"
    aria-autocomplete="list"
    aria-activedescendant={open && at >= 0 ? `${uid}-${at}` : undefined}
    autocomplete="off"
    spellcheck="false"
  />
  {#if open}
    <!-- The press is taken before the box loses the focus, which would close the list. -->
    <div class="offers" class:floating role="listbox" id="{uid}-list" aria-label="Keywords to choose" tabindex="-1" onmousedown={(e) => e.preventDefault()}>
      {#each rows as r, i (r.fresh ? '+' : r.word)}
        <button class="offer" class:active={i === at} id="{uid}-{i}" role="option" aria-selected={i === at} tabindex="-1" type="button" onclick={() => pick(r.word)} use:tooltip={r.fresh ? 'Use this word as you typed it' : 'Use this word, spelled this way'}>
          {#if r.fresh}
            <Icon name="plus" size={12} /> <span class="word">Add “{r.word}” as a new keyword</span>
          {:else}
            <span class="word">{r.word}</span><span class="muted note">{r.note}</span>
          {/if}
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .kwinput {
    position: relative;
    min-width: 0;
  }
  .kwinput input {
    width: 100%;
    padding: 0.3rem 0.55rem;
    border: 1px solid var(--field-border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--fg);
    font: inherit;
    font-size: var(--text-sm);
  }
  .kwinput input:focus {
    border-color: var(--accent);
    outline: 2px solid color-mix(in srgb, var(--accent) 22%, transparent);
  }
  .offers {
    margin-top: var(--space-1);
    padding: 0.2rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
  }
  .offers.floating {
    position: absolute;
    z-index: 5;
    top: 100%;
    left: 0;
    width: max-content;
    min-width: 100%;
    max-width: min(24rem, 80vw);
    box-shadow: var(--shadow-2);
  }
  .offer {
    display: flex;
    align-items: baseline;
    gap: 0.45rem;
    width: 100%;
    padding: 0.3rem 0.5rem;
    border: 0;
    border-radius: 6px;
    background: none;
    color: var(--fg);
    font: inherit;
    font-size: var(--text-sm);
    text-align: left;
    cursor: pointer;
  }
  .offer:hover,
  .offer.active {
    background: var(--surface-2);
  }
  .word {
    min-width: 0;
    overflow-wrap: anywhere;
  }
  .note {
    flex: none;
    margin-left: auto;
    font-size: var(--text-xs);
  }
</style>
