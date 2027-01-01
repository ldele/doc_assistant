<script lang="ts">
  // *Add keyword…* in the select bar (ADR-078, docs/wireframes/keywords.md): one word on every
  // selected document. Adding only: a word is removed on its document's page, where it can be read.
  // Added, it closes and ends the selection, as *Add to folder…* does; a refusal stays here.
  import { onMount } from 'svelte'
  import { addKeyword } from '../../lib/core/api'
  import { exitSelectMode, library, refreshDocuments } from '../../lib/library/documents.svelte'
  import { knownWords, wordKey } from '../../lib/library/keywordEdits'
  import { keywords } from '../../lib/library/keywords.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import Dialog from '../../shell/Dialog.svelte'
  import KeywordInput from './KeywordInput.svelte'

  const ids = [...library.selected]
  const papers = ids.length === 1 ? '1 paper' : `${ids.length.toLocaleString('en-US')} papers`
  const known = knownWords(library.list)

  let word = $state('')
  let busy = $state(false)
  let error = $state<string | null>(null)
  let box = $state<ReturnType<typeof KeywordInput> | null>(null)

  // How many have it already, said before it is added.
  const already = $derived.by(() => {
    const key = wordKey(word)
    if (key === '') return 0
    const chosen = new Set(ids)
    return library.list.filter((d) => chosen.has(d.id) && d.own_keywords.some((k) => wordKey(k) === key)).length
  })
  const allHaveIt = $derived(already === ids.length)

  onMount(() => box?.focus())

  function close(): void {
    library.addKeywordOpen = false
  }

  async function add(): Promise<void> {
    if (word.trim() === '' || busy || allHaveIt) return
    busy = true
    error = null
    try {
      await addKeyword(word, ids)
      keywords.countsStale = true
      await refreshDocuments()
      exitSelectMode()
    } catch (e) {
      error = `It was not added: ${e instanceof Error ? e.message : String(e)}`
      busy = false
    }
  }
</script>

<Dialog label="Add a keyword" width="26rem" onClose={close}>
  <h2 class="dialog-title">Add a keyword to {papers}</h2>
  <KeywordInput bind:this={box} bind:value={word} {known} placeholder="Keyword" onPick={(w) => (word = w)} onEnter={() => void add()} />
  <p class="small-hint">
    {#if allHaveIt}
      {ids.length === 1 ? 'This paper has it already.' : 'They all have it already.'}
    {:else if already > 0}
      {already.toLocaleString('en-US')} of them {already === 1 ? 'has' : 'have'} it already and {already === 1 ? 'is' : 'are'} left as {already === 1 ? 'it is' : 'they are'}.
    {:else}
      {ids.length === 1 ? 'This paper gets it.' : `These ${papers} get it. One that has it already is left as it is.`}
    {/if}
  </p>
  {#if error}<p class="small-err" role="alert">{error}</p>{/if}
  <div class="dialog-actions">
    <button class="btn" type="button" onclick={close} use:tooltip={'Close without adding a keyword'}>Cancel</button>
    <button class="btn btn-primary" type="button" disabled={word.trim() === '' || busy || allHaveIt} onclick={() => void add()} use:tooltip={'Put this keyword on the selected documents'}>{busy ? 'Adding…' : 'Add'}</button>
  </div>
</Dialog>
