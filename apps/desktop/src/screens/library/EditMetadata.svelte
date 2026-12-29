<script lang="ts">
  // Edit-metadata modal for one library document (ADR-013). Pre-filled with the *effective*
  // values (user override ?? auto-extracted); Save PATCHes the overrides, Reset drops them
  // (revert to auto). The backend dedups each field against its auto default, so saving an
  // untouched field creates no override.
  import type { LibraryDocument } from '../../lib/core/types'
  import ConfirmDialog from '../../shell/ConfirmDialog.svelte'
  import Icon from '../../shell/Icon.svelte'
  import Dialog from '../../shell/Dialog.svelte'
  import { checksOf } from '../../lib/library/needsALook.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    doc,
    onSave,
    onReset,
    onClose,
  }: {
    doc: LibraryDocument
    onSave: (patch: { title: string; authors: string; year: number | null }) => void
    onReset: () => void
    onClose: () => void
  } = $props()

  // The modal is mounted fresh per document (App unmounts it on close), so seeding the editable
  // fields from the prop's initial value is intentional — they must not reactively overwrite edits.
  // svelte-ignore state_referenced_locally
  let title = $state(doc.title ?? '')
  // svelte-ignore state_referenced_locally
  let authors = $state(doc.authors ?? '')
  // svelte-ignore state_referenced_locally
  let yearStr = $state(doc.year != null ? String(doc.year) : '')
  // Reset drops the user's overrides at once and nothing undoes it, so it is a danger action
  // and asks first (ADR-063 choice 4).
  let confirmingReset = $state(false)

  // svelte-ignore state_referenced_locally
  const toCheck = checksOf(doc.id)
  // The keyboard starts on the first field to check, else on the title.
  const first = toCheck[0]?.field ?? 'title'

  function note(field: 'title' | 'authors' | 'year'): string {
    const check = toCheck.find((c) => c.field === field)
    if (check) return ` (${check.label})`
    return doc.edited_fields.includes(field) ? ' (written by you)' : ''
  }

  function save(): void {
    const t = yearStr.trim()
    const year = t === '' ? null : Number.parseInt(t, 10)
    onSave({ title, authors, year: Number.isNaN(year as number) ? null : year })
  }
  function startAt(node: HTMLInputElement, field: string): void {
    if (field !== first) return
    node.focus()
    node.select()
  }
</script>

<Dialog label="Edit document metadata" {onClose}>
  <div class="dialog-head">
    <h2 class="dialog-title">Edit metadata</h2>
    <button class="iconbtn" onclick={onClose} aria-label="Close" type="button" use:tooltip={'Close without saving'}>
      <Icon name="x" size={16} />
    </button>
  </div>
  <p class="fname" title={doc.filename}>{doc.filename}</p>

  <label class="field">
    <span>Title{note('title')}</span>
    <input use:startAt={'title'} bind:value={title} placeholder="Document title" />
  </label>
  <label class="field">
    <span>Authors{note('authors')}</span>
    <input use:startAt={'authors'} bind:value={authors} placeholder="e.g. Jane Doe, John Smith" />
  </label>
  <label class="field">
    <span>Year{note('year')}</span>
    <input use:startAt={'year'} bind:value={yearStr} inputmode="numeric" placeholder="e.g. 2024" />
  </label>

  <p class="hint">
    What you write here is kept: a re-run never replaces it. Empty a field, or use Reset, to go
    back to the value read from the document.
  </p>

  <div class="mactions">
    <button class="btn btn-danger" onclick={() => (confirmingReset = true)} type="button" use:tooltip={'Drop your title, authors and year and go back to what was read from the file, after you confirm'}>
      <Icon name="rotate-ccw" size={14} /> Reset to default…
    </button>
    <span class="spacer"></span>
    <button class="btn" onclick={onClose} type="button" use:tooltip={'Close without saving'}>Cancel</button>
    <button class="btn btn-primary" onclick={save} type="button" use:tooltip={'Keep these values for this document'}>Save</button>
  </div>
</Dialog>

{#if confirmingReset}
  <ConfirmDialog
    title="Reset this document's metadata?"
    body="Your title, authors and year for {doc.filename} are removed, and the values found when it was indexed come back. Nothing undoes this."
    confirmLabel="Reset"
    confirmIcon={null}
    onConfirm={() => {
      confirmingReset = false
      onReset()
    }}
    onClose={() => (confirmingReset = false)}
  />
{/if}

<style>
  .iconbtn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.2rem;
    border: none;
    background: none;
    color: var(--fg-2);
    border-radius: 6px;
    cursor: pointer;
  }
  .iconbtn:hover {
    color: var(--fg);
    background: var(--surface-2);
  }
  .fname {
    margin: 0;
    font-size: var(--text-xs);
    color: var(--fg-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
  }
  .field span {
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--fg-2);
  }
  .field input {
    font: inherit;
    font-size: var(--text-md);
    padding: 0.45rem 0.55rem;
    border: 1px solid var(--field-border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--fg);
  }
  .field input:focus {
    outline: none;
    border-color: var(--accent);
  }
  .hint {
    margin: 0.1rem 0 0;
    font-size: var(--text-xs);
    color: var(--fg-2);
    line-height: 1.5;
  }
  .mactions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-2);
    margin-top: var(--space-2);
  }
  .spacer {
    flex: 1;
  }
</style>
