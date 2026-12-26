// A document whose file is not where the library expects it (ROADMAP 35): the words its tile and
// its page use. The reasons are the server's (`doc_assistant.library.missing_files`).

/** `file`: its folder is there and it is not. `drive`: the folder it was added from cannot be
 *  reached. `outside`: it lies outside this library's folders, so the app does not open it. */
export type MissingKind = 'file' | 'drive' | 'outside'

/** The few words on a tile or a row. */
export function missingLabel(kind: MissingKind): string {
  return kind === 'drive' ? 'Folder not reachable' : 'File missing'
}

/** The sentence hovering shows, after what the document can still do. */
export function missingWhy(kind: MissingKind): string {
  const why = {
    file: 'Its file is not where the library expects it.',
    drive: 'The folder it was added from cannot be reached. If it is on a drive, connect it.',
    outside: 'Its file is outside this library’s folders, so the app does not open it.',
  }[kind]
  return `${why} It can still be read and searched here.`
}

/** The least time between two looks at the disk when the window comes back to the front. */
export const LOOK_AGAIN_MS = 30_000

/** Whether coming back to the window is worth another look. `last` is null before the first. */
export function lookAgain(last: number | null, now: number): boolean {
  return last === null || now - last >= LOOK_AGAIN_MS
}
