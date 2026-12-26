// The words of `/library`'s short list. Pure, pinned by `listing.test.ts`.

import type { LibraryListing } from '../core/types'
import type { LibraryCollection } from '../library/library'

type Counts = Pick<LibraryListing, 'matching' | 'documents'>

/** Over the list. A list that is whole does not say it was cut. */
export function listingHeading(l: Counts): string {
  const shown = l.documents.length
  if (l.matching <= shown) return shown === 1 ? 'The document' : 'Newest first'
  return `The ${shown} added last, of ${l.matching.toLocaleString('en-US')}`
}

/** What *Open the Library* opens: the type of file asked for when there is one, else every
 *  document. The Library has no list by state of the text, so a health filter opens it whole. */
export function listingCollection(l: Pick<LibraryListing, 'format' | 'matching'>): LibraryCollection {
  return l.format && l.matching > 0 ? { kind: 'type', value: l.format } : { kind: 'all' }
}
