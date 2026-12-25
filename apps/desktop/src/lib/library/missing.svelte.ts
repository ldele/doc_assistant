// Which documents' files are gone, read beside the document list and never inside it: the answer
// comes from the disk, so the list is drawn first and the marks follow (ROADMAP 35).

import { listMissingFiles } from '../core/api'
import { lookAgain, type MissingKind } from './missing'

export const missing = $state({
  /** By document id. Empty until the first answer: unknown is not shown as missing. */
  kinds: {} as Record<string, MissingKind>,
})

let lastLook: number | null = null
let token = 0

/** Ask again. A failure keeps the marks already shown. */
export async function refreshMissing(): Promise<void> {
  lastLook = Date.now()
  const mine = ++token
  try {
    const { missing: found } = await listMissingFiles()
    if (mine === token) missing.kinds = found
  } catch {
    // keep the prior marks
  }
}

/** The window came back to the front: a drive may have been connected meanwhile. */
export function onWindowBack(): void {
  if (lookAgain(lastLook, Date.now())) void refreshMissing()
}
