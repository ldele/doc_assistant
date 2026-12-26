<script lang="ts">
  // `/library` (2026-12-24): the documents added last, each opening in the Library, and the way to
  // the rest of them. The counts are the answer's own text, above.
  import Icon from '../../shell/Icon.svelte'
  import type { LibraryListing } from '../../lib/core/types'
  import type { LibraryCollection } from '../../lib/library/library'
  import { authorLabel } from '../../lib/library/library'
  import { listingCollection, listingHeading } from '../../lib/chat/listing'
  import { tooltip } from '../../lib/shell/tooltip'

  let {
    listing,
    onOpenDocument,
    onOpenLibrary,
  }: {
    listing: LibraryListing
    onOpenDocument?: (id: string) => void
    onOpenLibrary?: (c: LibraryCollection) => void
  } = $props()
</script>

<section class="listing" aria-label="Documents in the library">
  {#if listing.documents.length > 0}
    <h4>{listingHeading(listing)}</h4>
    <ul>
      {#each listing.documents as d (d.id)}
        {@const by = [authorLabel(d), d.year ?? ''].filter(Boolean).join(' · ')}
        <li>
          <button class="doc" onclick={() => onOpenDocument?.(d.id)} type="button" use:tooltip={`Open “${d.title}” in the Library`}>
            <Icon name="file-text" size={13} />
            <span class="title">{d.title}</span>
            {#if by}<span class="by muted">{by}</span>{/if}
          </button>
        </li>
      {/each}
    </ul>
  {/if}
  <button class="btn btn-quiet" onclick={() => onOpenLibrary?.(listingCollection(listing))} type="button" use:tooltip={'Go to the Library, where every document is listed and can be searched'}>
    Open the Library
  </button>
</section>

<style>
  .listing {
    margin-top: var(--space-2);
    max-width: 48rem;
  }
  h4 {
    margin: 0 0 var(--space-1);
    font-size: var(--text-sm);
    font-weight: 600;
    color: var(--fg-2);
  }
  ul {
    list-style: none;
    margin: 0 0 var(--space-2);
    padding: 0;
  }
  .doc {
    font: inherit;
    font-size: var(--text-sm);
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 0.45rem;
    width: 100%;
    min-height: 1.75rem;
    text-align: left;
    cursor: pointer;
    color: var(--fg);
    background: none;
    border: none;
    border-radius: 6px;
    padding: 0.2rem 0.4rem;
  }
  .doc:hover {
    background: var(--surface-2);
    color: var(--accent);
  }
  .title,
  .by {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .by {
    max-width: 18rem;
  }
  @media (max-width: 640px) {
    .doc {
      grid-template-columns: auto minmax(0, 1fr);
    }
    .by {
      grid-column: 2;
      max-width: none;
    }
  }
</style>
