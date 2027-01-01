<script lang="ts">
  // The keywords of the open document (ADR-078, docs/wireframes/keywords.md): the reader's own, then
  // the ones the app found. Pressing one shows the Library filtered by it. *Edit keywords…* edits in
  // the block itself, and each press is kept at once, so there is nothing to save.
  //
  // At rest the words come from the Library's list, so they are there with the page. The words the
  // reader removed are read when editing starts.
  import { tick, untrack } from 'svelte'
  import type { LibraryDocument, PaperKeywords } from '../../lib/core/types'
  import { addKeyword, getPaperKeywords, putBackKeyword, removeKeyword } from '../../lib/core/api'
  import { library, refreshDocuments } from '../../lib/library/documents.svelte'
  import { knownWords, wordKey } from '../../lib/library/keywordEdits'
  import { keywords } from '../../lib/library/keywords.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Icon from '../../shell/Icon.svelte'
  import KeywordInput from '../library/KeywordInput.svelte'

  let { doc, onFilter }: { doc: LibraryDocument; onFilter: (word: string) => void } = $props()

  /** The app's words shown before *N more*: about two lines. Structural. */
  const FOUND_SHOWN = 8

  let editing = $state(false)
  let words = $state<PaperKeywords | null>(null)
  let error = $state<string | null>(null)
  let typed = $state('')
  let all = $state(false)
  let box = $state<ReturnType<typeof KeywordInput> | null>(null)
  let editButton = $state<HTMLButtonElement | null>(null)

  const own = $derived(words?.own ?? doc.own_keywords)
  const found = $derived(words?.found ?? doc.keywords.slice(doc.own_keywords.length))
  // One word is never hidden behind a button as wide as it.
  const shown = $derived(all || editing || found.length <= FOUND_SHOWN + 1 ? found : found.slice(0, FOUND_SHOWN))
  const known = $derived(editing ? knownWords(library.list.filter((d) => d.id !== doc.id)) : [])
  const except = $derived(new Set(own.map(wordKey)))

  // The list was read again: it has what was changed here.
  $effect(() => {
    void doc
    untrack(() => {
      if (!editing) words = null
    })
  })

  // Presses are sent one after the other, so the last answer is the last state.
  let queue: Promise<void> = Promise.resolve()
  function change(write: () => Promise<PaperKeywords>): void {
    // The pressed button goes away with its word, and would take the focus with it.
    box?.focus()
    queue = queue.then(async () => {
      try {
        words = await write()
        error = null
        keywords.countsStale = true
        void refreshDocuments()
      } catch (e) {
        error = `This was not kept: ${e instanceof Error ? e.message : String(e)}`
      }
    })
  }

  function edit(): void {
    editing = true
    void getPaperKeywords(doc.id).then(
      (w) => (words = w),
      () => (error = 'The words you removed could not be read right now.'),
    )
    void tick().then(() => box?.focus())
  }

  /** *Esc*: a word half typed is dropped, where *Done* keeps it. */
  function leave(): void {
    typed = ''
    done()
  }

  function done(): void {
    if (typed.trim() !== '') add(typed)
    editing = false
    error = null
    void tick().then(() => editButton?.focus())
  }

  function add(word: string): void {
    typed = ''
    if (word.trim() === '' || except.has(wordKey(word))) return
    change(async () => {
      await addKeyword(word, [doc.id])
      return getPaperKeywords(doc.id)
    })
  }

  function remove(word: string): void {
    change(() => removeKeyword(doc.id, word))
  }

  function putBack(word: string): void {
    change(() => putBackKeyword(doc.id, word))
  }

  function onKey(e: KeyboardEvent): void {
    if (!editing || e.key !== 'Escape' || e.defaultPrevented) return
    e.preventDefault()
    e.stopPropagation()
    leave()
  }
</script>

<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
<section class="doc-block" aria-labelledby="keywords-h" onkeydown={onKey}>
  <div class="doc-block-top">
    <h3 id="keywords-h">Keywords</h3>
    {#if editing}
      <button class="btn btn-primary" type="button" onclick={done} use:tooltip={'Close the editor; every change is already kept'}>Done</button>
    {:else}
      <button class="btn" type="button" bind:this={editButton} onclick={edit} use:tooltip={'Add words of your own, or remove wrong ones from this paper'}>Edit keywords…</button>
    {/if}
  </div>

  {#if editing || own.length > 0}
    <div class="row">
      <span class="muted name">Yours</span>
      <div class="words">
        {#each own as w (w)}
          {#if editing}
            <span class="word own">{w}<button class="btn btn-quiet btn-icon act" type="button" aria-label="Remove {w}" onclick={() => remove(w)} use:tooltip={'Remove it from this paper'}><Icon name="x" size={12} /></button></span>
          {:else}
            <button class="word own press" type="button" onclick={() => onFilter(w)} use:tooltip={'Show every paper with this keyword'}>{w}</button>
          {/if}
        {/each}
        {#if editing}
          <div class="box">
            <KeywordInput bind:this={box} bind:value={typed} {known} {except} other floating offerNew placeholder="Add a keyword" onPick={add} onEnter={() => add(typed)} onLeave={leave} />
          </div>
        {/if}
      </div>
    </div>
  {/if}

  {#if found.length > 0}
    <div class="row">
      <span class="muted name">Found by the app</span>
      <div class="words">
        {#each shown as w (w)}
          {#if editing}
            <span class="word"
              >{w}<button class="btn btn-quiet btn-icon act" type="button" aria-label="Make {w} yours" onclick={() => add(w)} use:tooltip={'Make it yours: it stays when the app finds its words again'}><Icon name="plus" size={12} /></button><button class="btn btn-quiet btn-icon act" type="button" aria-label="Remove {w}" onclick={() => remove(w)} use:tooltip={'Remove it from this paper'}><Icon name="x" size={12} /></button></span
            >
          {:else}
            <button class="word press" type="button" onclick={() => onFilter(w)} use:tooltip={'Show every paper with this keyword'}>{w}</button>
          {/if}
        {/each}
        {#if !editing && (shown.length < found.length || all)}
          <button class="btn btn-quiet" type="button" aria-expanded={all} onclick={() => (all = !all)} use:tooltip={all ? 'Show the first keywords only' : 'Show every keyword the app found'}>{all ? 'Fewer' : `${found.length - shown.length} more`}</button>
        {/if}
      </div>
    </div>
  {/if}

  {#if editing && words && words.removed.length > 0}
    <div class="row">
      <span class="muted name">Removed</span>
      <div class="words">
        {#each words.removed as w (w)}
          <span class="word gone"><s>{w}</s><button class="btn btn-quiet back" type="button" aria-label="Put back {w}" onclick={() => putBack(w)} use:tooltip={'Return it to the words the app found'}>Put back</button></span>
        {/each}
      </div>
    </div>
  {/if}

  {#if !editing && own.length + found.length === 0}
    <p class="muted none">None yet. A word you put on several papers groups them in the Library’s filter.</p>
  {/if}
  {#if error}<p class="small-err" role="alert">{error}</p>{/if}
</section>

<style>
  /* The words go under their name when the page is too narrow for both. */
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0.2rem var(--space-3);
    margin-top: 0.45rem;
    font-size: var(--text-sm);
  }
  .name {
    flex: 0 0 7.5rem;
  }
  .words {
    flex: 1 1 15rem;
    min-width: 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.35rem;
  }
  .word {
    display: inline-flex;
    align-items: center;
    gap: 0.15rem;
    max-width: 100%;
    padding: 0.12rem 0.6rem;
    border: 1px solid var(--control-border);
    border-radius: 999px;
    background: none;
    color: var(--fg);
    font: inherit;
    line-height: 1.5;
    overflow-wrap: anywhere;
    text-align: left;
  }
  .word.own {
    border-color: color-mix(in srgb, var(--accent) 45%, transparent);
    background: color-mix(in srgb, var(--accent) 12%, transparent);
  }
  .word.gone {
    border-style: dashed;
    color: var(--fg-2);
  }
  .press {
    cursor: pointer;
  }
  .press:hover {
    border-color: var(--accent);
  }
  /* Inside a word: round, and small enough to leave the word its height. */
  .word .btn {
    padding: 0.2rem;
    border-radius: 999px;
    font-size: var(--text-xs);
  }
  .act:last-child {
    margin-right: -0.4rem;
  }
  .word .back {
    margin-right: -0.4rem;
    padding: 0 0.4rem;
    color: var(--accent);
  }
  .box {
    width: 13rem;
    max-width: 100%;
  }
  .none {
    margin: 0.4rem 0 0;
    font-size: var(--text-sm);
  }
</style>
