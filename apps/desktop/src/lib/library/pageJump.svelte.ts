// A place on a document's page asked for from elsewhere: a page of the source pane, or a block.
// *Needs a look* and the sidebar's search ask; `DocumentPage` serves each request once, when that
// document is the one on screen.

export interface PageJump {
  docId: string
  /** Open the source pane here; null opens it at the start. */
  page?: number | null
  /** Scroll the page to this element instead. */
  block?: string
  nonce: number
}

export const pageJump = $state({ asked: null as PageJump | null })

let nonce = 0

export function showOnPage(jump: Omit<PageJump, 'nonce'>): void {
  pageJump.asked = { ...jump, nonce: ++nonce }
}
