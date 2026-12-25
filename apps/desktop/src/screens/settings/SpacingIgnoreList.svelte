<script lang="ts">
  // Settings > Documents, *Letter spacing*: what a letter-spaced word is, by an example, and the
  // ignore list (ADR-056 point 5): every document the list names, with its runs, and the way to empty it. Removing writes the list only; the documents
  // it named re-extract when their text is re-run, so Undo is safe until then and replaces the
  // confirmation a destructive button would otherwise need (inform, don't block).
  import type { IgnoreListEntry, IgnoreListRemoved } from '../../lib/core/types'
  import { getIgnoreList, removeIgnoreEntries, restoreIgnoreList } from '../../lib/core/api'
  import { removedNote } from '../../lib/library/spacing'
  import { openRerun } from '../../lib/library/reingest.svelte'
  import { shell } from '../../lib/shell/shell.svelte'
  import ConfirmDialog from '../../shell/ConfirmDialog.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  // *Re-run text now…*: the list takes effect through the text. Settings closes first, so the
  // dialog opens over the window the person came from.
  function rerunText(ids: string[], label: string): void {
    shell.showSettings = false
    openRerun(ids, label, ['text'])
  }

  let entries = $state<IgnoreListEntry[] | null>(null)
  let error = $state<string | null>(null)
  let busy = $state(false)
  let open = $state<Set<string>>(new Set())
  let removed = $state<{ result: IgnoreListRemoved; ids: string[] } | null>(null)
  // A removal is a danger action: red, named, and confirmed first, though Undo follows it
  // (ADR-063 choice 4). What waits on the confirm: one document's entry, or `null` for all.
  let confirmRemove = $state<{ sha256: string | null } | null>(null)
  const pendingEntry = $derived(
    confirmRemove?.sha256 ? (entries ?? []).find((e) => e.sha256 === confirmRemove?.sha256) ?? null : null,
  )

  void load()

  async function load(): Promise<void> {
    try {
      entries = (await getIgnoreList()).entries
      error = null
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    }
  }

  function summary(e: IgnoreListEntry): string {
    if (e.keep_all) return 'every run kept'
    const parts: string[] = []
    if (e.kept.length) parts.push(`${e.kept.length} ${e.kept.length === 1 ? 'run' : 'runs'} kept`)
    const yours = Object.keys(e.spacing).length
    if (yours) parts.push(`${yours} ${yours === 1 ? 'run' : 'runs'} spaced your way`)
    return parts.join(' · ')
  }

  async function remove(sha256: string | null): Promise<void> {
    busy = true
    error = null
    const ids = (entries ?? [])
      .filter((e) => sha256 === null || e.sha256 === sha256)
      .map((e) => e.document_id)
      .filter((id): id is string => id !== null)
    try {
      const result = await removeIgnoreEntries(sha256)
      removed = { result, ids }
      await load()
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    } finally {
      busy = false
    }
  }

  async function undo(): Promise<void> {
    if (!removed) return
    busy = true
    try {
      entries = (await restoreIgnoreList(removed.result.previous)).entries
      removed = null
    } catch (e) {
      error = e instanceof Error ? e.message : String(e)
    } finally {
      busy = false
    }
  }

  function toggle(sha: string): void {
    const next = new Set(open)
    if (next.has(sha)) next.delete(sha)
    else next.add(sha)
    open = next
  }
</script>

<h4 class="set-head">Letter spacing</h4>
<section class="set-box list" data-set="spacing">
  <span class="set-name">Letter-spacing ignore list</span>
  <p class="set-hint">
    Some papers print a word with a space between its letters, such as <code>N E U R O N S</code>.
    Provenote reads it as <code>NEURONS</code>, so a search finds it. Listed here are the words you
    chose to keep as printed, or to space your own way.
  </p>
  {#if error}
    <p class="err" role="alert">{error}</p>
  {/if}

  {#if entries === null && !error}
    <p class="set-hint">Loading…</p>
  {:else if entries && entries.length === 0 && !removed}
    <p class="set-hint empty">The list is empty. A document with such words lists them at the foot of its page, where you can keep one.</p>
  {:else if entries}
    {#if entries.length > 0}
      <p class="set-hint">A change takes effect when that document's text is re-run.</p>
    {/if}
    <ul class="entries">
      {#each entries as e (e.sha256)}
        <li>
          <div class="row">
            <span class="name" title={e.file}>{e.file}</span>
            <span class="what">{summary(e)}{#if e.document_id === null}{' · not in this library'}{/if}</span>
            <span class="spacer"></span>
            {#if !e.keep_all}
              <button class="btn btn-quiet" type="button" aria-expanded={open.has(e.sha256)} onclick={() => toggle(e.sha256)} use:tooltip={open.has(e.sha256) ? 'Hide this document’s runs' : 'List the runs this document keeps spaced'}>
                {open.has(e.sha256) ? 'Hide runs' : 'Show runs'}
              </button>
            {/if}
            <button class="btn btn-danger" type="button" disabled={busy} onclick={() => (confirmRemove = { sha256: e.sha256 })} use:tooltip={'Take this document off the list, after you confirm; its runs go back to the rule'}>Remove…</button>
          </div>
          {#if open.has(e.sha256)}
            <ul class="runs">
              {#each e.kept as run (run)}<li><code>{run}</code> <span class="what">kept as extracted</span></li>{/each}
              {#each Object.entries(e.spacing) as [run, chosen] (run)}
                <li><code>{run}</code> <span class="what">as</span> <code>{chosen}</code></li>
              {/each}
            </ul>
          {/if}
        </li>
      {/each}
    </ul>
    {#if entries.length > 0}
      <button class="btn btn-danger" type="button" disabled={busy} onclick={() => (confirmRemove = { sha256: null })} use:tooltip={'Empty the list, after you confirm; every run goes back to the rule'}>Remove all…</button>
    {/if}
  {/if}

  {#if removed}
    <div class="undo" role="status">
      <p>{removedNote(removed.result.removed, removed.ids.length)}</p>
      <div class="acts">
        <button class="btn btn-primary" type="button" disabled={busy} onclick={undo} use:tooltip={'Put back what was just removed'}>Undo</button>
        {#if removed.ids.length > 0}
          <button
            class="btn"
            type="button"
            onclick={() =>
              rerunText(
                removed?.ids ?? [],
                removed && removed.ids.length === 1 ? (removed.result.documents[0] ?? '1 document') : `${removed?.ids.length ?? 0} documents`,
              )}
            use:tooltip={'Re-run the text of the documents just changed, so the change applies'}
          >
            Re-run text now…
          </button>
        {/if}
      </div>
    </div>
  {/if}
</section>

{#if confirmRemove && (confirmRemove.sha256 === null || pendingEntry)}
  {@const n = (entries ?? []).length}
  <ConfirmDialog
    title={pendingEntry
      ? `Remove ${pendingEntry.file} from the ignore list?`
      : n === 1
        ? 'Remove the one document on the ignore list?'
        : `Remove all ${n} documents from the ignore list?`}
    body={pendingEntry
      ? `On this document: ${summary(pendingEntry)}. Those runs follow the letter-spacing rule again the next time its text is re-run. Undo, shown after, puts the entry back.`
      : 'Every run kept or spaced your way follows the letter-spacing rule again the next time each text is re-run. Undo, shown after, puts the list back.'}
    confirmLabel={pendingEntry ? 'Remove' : 'Remove all'}
    confirmIcon={null}
    {busy}
    onConfirm={async () => {
      const sha = confirmRemove?.sha256 ?? null
      await remove(sha)
      confirmRemove = null
    }}
    onClose={() => (confirmRemove = null)}
  />
{/if}

<style>
  .list {
    padding: 0.65rem 0.85rem;
  }
  .empty {
    margin-top: 0.5rem;
  }
  .err {
    margin: 0.4rem 0 0;
    font-size: var(--text-sm);
    color: var(--danger);
  }
  .entries {
    list-style: none;
    margin: 0.6rem 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }
  .row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    padding: 0.45rem 0.6rem;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .name {
    font-weight: 600;
    font-size: var(--text-md);
    overflow-wrap: anywhere;
    min-width: 0;
  }
  .what {
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  .spacer {
    flex: 1;
  }
  .runs {
    margin: 0.3rem 0 0 0.8rem;
    padding: 0;
    list-style: none;
    font-size: var(--text-sm);
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }
  code {
    font-size: var(--text-meta);
    overflow-wrap: anywhere;
  }
  .undo {
    margin-top: 0.6rem;
    padding: 0.6rem 0.75rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface-2);
  }
  .undo p {
    margin: 0 0 0.5rem;
    font-size: var(--text-md);
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
</style>
