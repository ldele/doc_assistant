<script lang="ts">
  // Two-pane keyword-filter overlay (docs/specs/feature-keyword-filter-overlay.md). Left: a
  // searchable keyword list (Zotero mechanics — AND, grey-out unavailable, most-used-on-top); right:
  // a live preview of the matching documents. Live commit (no Apply): toggling a keyword updates the
  // real selection immediately, so this shares App's `facetList` (from `keywordFacets`) + `previewDocs`
  // (the faceted+sorted grid docs). Reuses the EditMetadata modal shell (scrim + centered dialog,
  // Esc-to-close, autofocused control). Dumb by design — App owns the selection + the filter math.
  // *Manage keywords…* is a door to that view, so it opens it through `keywords.svelte.ts`.
  import type { KeywordFacet } from '../../lib/library/library'
  import type { KeywordFamily, LibraryDocument } from '../../lib/core/types'
  import { authorLabel, familyByCanonical, splitOwnFacets } from '../../lib/library/library'
  import { openManageKeywords } from '../../lib/library/keywords.svelte'
  import Icon from '../../shell/Icon.svelte'
  import Dialog from '../../shell/Dialog.svelte'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    facets,
    own,
    previewDocs,
    selectedCount,
    families,
    docCounts,
    onToggle,
    onClear,
    onClose,
  }: {
    facets: KeywordFacet[]
    /** The facets with a word the user put on a document (ADR-078): listed first, even on one. */
    own: Set<string>
    previewDocs: LibraryDocument[]
    selectedCount: number
    families: KeywordFamily[]
    // Documents per unit over the *unfiltered* pool, so the rare set stays put while you filter
    // (PR-2.7 F4). `KeywordFacet.count` is relative to the faceted pool and would shift.
    docCounts: Map<string, number>
    onToggle: (value: string) => void
    onClear: () => void
    onClose: () => void
  } = $props()

  let query = $state('')
  // A facet's value that matches a family's canonical -> "N forms" subtitle + hover (feature-
  // tag-families.md, PR-1 DoD: "the overlay renders a family as an atomic entry").
  const familyMap = $derived(familyByCanonical(families))

  // The 1-doc tail is half of a real corpus's keyword list and partitions nothing (PR-2.7 F4), so
  // it is collapsed behind a toggle by default. Search is the escape hatch — a specialist typing
  // `va1v` still finds it — which is why the query path searches ALL facets, demoted or not.
  const split = $derived(splitOwnFacets(facets, own, docCounts))
  let showRare = $state(false)

  // The overlay's own search box filters the keyword list by substring. Selected keywords always
  // stay visible (so a search can't hide a chip you still need to unselect), matching Zotero.
  const shown = $derived.by(() => {
    const q = query.trim().toLowerCase()
    const rest = facets.filter((f) => !own.has(f.value))
    const found = (list: KeywordFacet[]) =>
      q === '' ? list : list.filter((f) => f.selected || f.value.toLowerCase().includes(q))
    return {
      own: found(split.own),
      app: q !== '' ? found(rest) : showRare ? [...split.common, ...split.rare] : split.common,
    }
  })
  // The two headings show once the user has a word of their own; before that it is one list.
  const appHeading = $derived(
    query.trim() === '' && !showRare && split.rare.length > 0 ? 'Found by the app, on 2 papers or more' : 'Found by the app',
  )
  const rareHidden = $derived(query.trim() === '' && !showRare ? split.rare.length : 0)

  function autofocus(node: HTMLInputElement): void {
    node.focus()
  }

  function byline(d: LibraryDocument): string {
    const a = authorLabel(d)
    const y = d.year != null ? String(d.year) : ''
    return a && y ? `${a} · ${y}` : a || y
  }
</script>

{#snippet row(f: KeywordFacet)}
  {@const fam = familyMap.get(f.value)}
  <button
    class="kwrow"
    class:selected={f.selected}
    class:unavailable={!f.available}
    type="button"
    aria-pressed={f.selected}
    disabled={!f.available && !f.selected}
    use:tooltip={fam && fam.aliases.length > 0
      ? `Also matches: ${fam.aliases.join(', ')}`
      : !f.available && !f.selected
        ? `No documents match “${f.value}” with the current filters`
        : undefined}
    onclick={() => onToggle(f.value)}
  >
    <span class="tick">{#if f.selected}<Icon name="check" size={13} />{/if}</span>
    <span class="kwtext">
      <span class="kwname">{f.value}</span>
      {#if fam && fam.aliases.length > 0}
        <span class="kwforms">{fam.aliases.length + 1} forms</span>
      {/if}
    </span>
    {#if !f.selected}<span class="kwcount">{f.count}</span>{/if}
  </button>
{/snippet}

<Dialog label="Filter documents by keyword" width="52rem" height="min(84vh, 620px)" gap="var(--space-3)" {onClose}>
  <div class="dialog-head">
    <h2 class="dialog-title">Filter by keyword</h2>
    <button class="iconbtn" onclick={onClose} aria-label="Close" type="button" use:tooltip={'Close the keyword filter'}>
      <Icon name="x" size={16} />
    </button>
  </div>

  <div class="panes">
    <!-- Left: searchable keyword picker -->
    <section class="pane" aria-label="Keywords">
      <div class="searchrow">
        <Icon name="search" size={14} />
        <input use:autofocus bind:value={query} placeholder="Search keywords" aria-label="Search keywords" />
        {#if query}
          <button class="clearq" onclick={() => (query = '')} aria-label="Clear search" type="button" use:tooltip={'Empty the search'}>
            <Icon name="x" size={13} />
          </button>
        {/if}
      </div>
      <div class="kwlist" role="group" aria-label="Keyword filters">
        {#if shown.own.length > 0}<h3 class="kwgroup">Yours</h3>{/if}
        {#each shown.own as f (f.value)}{@render row(f)}{/each}
        {#if split.own.length > 0 && shown.app.length > 0}<h3 class="kwgroup">{appHeading}</h3>{/if}
        {#each shown.app as f (f.value)}{@render row(f)}{/each}
        {#if shown.own.length + shown.app.length === 0}
          <p class="nomatch">No keywords match “{query.trim()}”.</p>
        {/if}
      </div>
      {#if rareHidden > 0 || (query.trim() === '' && split.rare.length > 0)}
        <button class="raretoggle" onclick={() => (showRare = !showRare)} type="button" use:tooltip={showRare ? 'Hide the keywords found on only one document' : 'List the keywords found on only one document too'}>
          <!-- The icon set has only `chevron-right`; rotating it is the standard disclosure
               affordance and avoids adding two glyphs for one control. -->
          <span class="chev" class:open={showRare}><Icon name="chevron-right" size={12} /></span>
          {showRare ? `Hide rare (${split.rare.length})` : `Show rare (${split.rare.length})`}
          <span class="rarehint">on 1 document — search still finds them</span>
        </button>
      {/if}
      <div class="kwlistfoot">
        {#if selectedCount > 0}
          <button class="clearall" onclick={onClear} type="button" use:tooltip={'Stop filtering by any keyword'}>
            <Icon name="x" size={12} /> Clear {selectedCount} selected
          </button>
        {/if}
        <button class="managebtn" onclick={openManageKeywords} type="button" use:tooltip={'Mark forms, rename or add concepts'}>Manage keywords…</button>
      </div>
    </section>

    <!-- Right: live preview of the matching documents -->
    <section class="pane preview" aria-label="Matching documents">
      <p class="previewhead">
        {previewDocs.length.toLocaleString('en-US')} document{previewDocs.length === 1 ? '' : 's'}
      </p>
      <div class="doclist">
        {#each previewDocs as d (d.id)}
          <div class="docrow" title={d.filename}>
            <span class="docmark"><Icon name="file-text" size={14} /></span>
            <span class="doctext">
              <span class="doctitle">{d.title ?? d.filename}</span>
              {#if byline(d)}<span class="docby">{byline(d)}</span>{/if}
            </span>
          </div>
        {:else}
          <p class="nomatch">No documents match the selected keywords.</p>
        {/each}
      </div>
    </section>
  </div>
</Dialog>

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
  /* Two equal panes, each scrolling on its own; the modal height is fixed so both stay reachable. */
  .panes {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: var(--space-3);
    overflow: hidden;
  }
  .pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
    gap: var(--space-2);
  }
  .pane.preview {
    border-left: 1px solid var(--border);
    padding-left: var(--space-3);
  }
  .searchrow {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.5rem;
    border: 1px solid var(--field-border);
    border-radius: 8px;
    background: var(--bg);
    color: var(--fg-2);
    flex: none;
  }
  .searchrow:focus-within {
    border-color: var(--accent);
  }
  .searchrow input {
    font: inherit;
    font-size: var(--text-md);
    border: none;
    background: none;
    color: var(--fg);
    width: 100%;
    min-width: 0;
    outline: none;
  }
  .clearq {
    display: inline-flex;
    border: none;
    background: none;
    color: var(--fg-2);
    cursor: pointer;
    padding: 0;
  }
  .clearq:hover {
    color: var(--fg);
  }
  .kwlist {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
    padding-right: 0.2rem;
  }
  .kwgroup {
    margin: 0.35rem 0.45rem 0.1rem;
    font-size: var(--text-xs);
    font-weight: 600;
    color: var(--fg-2);
  }
  .kwrow {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    width: 100%;
    text-align: left;
    font: inherit;
    font-size: var(--text-sm);
    cursor: pointer;
    border: 1px solid transparent;
    background: none;
    color: var(--fg);
    border-radius: 7px;
    padding: 0.32rem 0.45rem;
  }
  .kwrow:hover {
    background: var(--surface-2);
  }
  .kwrow.selected {
    background: color-mix(in srgb, var(--accent) 14%, transparent);
    color: var(--fg);
    font-weight: 600;
  }
  .kwrow.unavailable {
    color: var(--fg-2);
    opacity: 0.45;
    cursor: not-allowed;
  }
  .tick {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 14px;
    flex: none;
    color: var(--accent);
  }
  .kwtext {
    flex: 1;
    min-width: 0;
    display: flex;
    align-items: baseline;
    gap: 0.4rem;
  }
  .kwname {
    min-width: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kwforms {
    font-size: var(--text-xs);
    color: var(--fg-2);
    flex: none;
  }
  .kwcount {
    font-size: var(--text-xs);
    font-variant-numeric: tabular-nums;
    color: var(--fg-2);
    flex: none;
  }
  .raretoggle {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    flex: none;
    border: none;
    background: none;
    padding: 0.2rem 0;
    font: inherit;
    font-size: var(--text-meta);
    color: var(--fg-2);
    cursor: pointer;
    text-align: left;
  }
  .raretoggle:hover {
    color: var(--fg);
  }
  .rarehint {
    color: var(--fg-2);
    font-size: var(--text-xs);
  }
  .chev {
    display: inline-flex;
    transition: transform 0.12s ease;
  }
  .chev.open {
    transform: rotate(90deg);
  }
  .kwlistfoot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2);
    flex: none;
  }
  .clearall {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font: inherit;
    font-size: var(--text-meta);
    cursor: pointer;
    border: none;
    background: none;
    color: var(--fg-2);
    padding: 0.2rem 0;
    flex: none;
  }
  .clearall:hover {
    color: var(--fg);
  }
  .managebtn {
    font: inherit;
    font-size: var(--text-meta);
    cursor: pointer;
    border: none;
    background: none;
    color: var(--accent);
    padding: 0.2rem 0;
    flex: none;
    margin-left: auto;
  }
  .managebtn:hover {
    text-decoration: underline;
  }
  .previewhead {
    margin: 0;
    font-size: var(--text-xs);
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--fg-2);
    flex: none;
  }
  .doclist {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
  }
  .docrow {
    display: flex;
    align-items: flex-start;
    gap: 0.45rem;
    padding: 0.32rem 0.2rem;
    border-radius: 7px;
    min-width: 0;
  }
  .docrow:hover {
    background: var(--surface-2);
  }
  .docmark {
    color: var(--accent);
    display: inline-flex;
    padding-top: 0.1rem;
    flex: none;
  }
  .doctext {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .doctitle {
    font-size: var(--text-sm);
    line-height: 1.3;
    color: var(--fg);
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
  }
  .docby {
    font-size: var(--text-xs);
    color: var(--fg-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .nomatch {
    margin: 0.4rem 0.2rem;
    font-size: var(--text-meta);
    color: var(--fg-2);
  }
  /* Mobile: stack the panes vertically, splitting the modal height between them. */
  @media (max-width: 640px) {
    .panes {
      grid-template-columns: 1fr;
      grid-template-rows: 1fr 1fr;
    }
    .pane.preview {
      border-left: none;
      padding-left: 0;
      border-top: 1px solid var(--border);
      padding-top: var(--space-2);
    }
  }
</style>
