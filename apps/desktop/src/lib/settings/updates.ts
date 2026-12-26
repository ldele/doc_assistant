// Pure display logic for the update check (ADR-044). No fetch, no runes — kept plain `.ts` so
// `node:test` can run it (apps/desktop/CLAUDE.md: `.svelte.ts` needs the compiler).
//
// The one rule these functions encode: an `unknown` state never gets a reassuring sentence.
// "Couldn't check" and "you're up to date" must not be confusable, because the user's next
// action differs — go look manually, or do nothing.

import type { UpdateStatus } from '../core/types/updates'

/** Every version, with its notes: for a person whose check could not run. */
export const RELEASES_PAGE = 'https://github.com/ldele/doc_assistant/releases'

export interface UpdateSentence {
  /** The headline the section (or banner) shows. */
  headline: string
  /** Supporting line — the reason for 'unknown', the version for the others. Never reassuring
   *  when the check did not complete. */
  detail: string
  /** Whether to offer the "Get the update" link. Only ever true for a confirmed newer release. */
  showLink: boolean
  /** Tone for styling: 'info' is the actionable case, 'muted' the quiet ones. */
  tone: 'info' | 'ok' | 'muted'
}

export function describeUpdate(status: UpdateStatus): UpdateSentence {
  if (status.state === 'update_available' && status.latest_version) {
    return {
      headline: `Version ${status.latest_version} is available`,
      detail: `You're running ${status.current_version}. Download and install it yourself; Provenote never installs anything for you.`,
      showLink: true,
      tone: 'info',
    }
  }
  if (status.state === 'current') {
    return {
      headline: `Provenote ${status.current_version} is up to date`,
      detail: asOf(status.checked_at),
      showLink: false,
      tone: 'ok',
    }
  }
  // Nobody has asked yet, which is not a check that failed (the router's answer with the automatic
  // check off and nothing cached).
  if (status.reason === 'not checked yet') {
    return {
      headline: `Provenote ${status.current_version}`,
      detail: 'No check has run yet, so whether a newer version exists is not known.',
      showLink: false,
      tone: 'muted',
    }
  }
  return {
    headline: "Couldn't check for updates",
    // The backend's reason is written for a person and is safe to show verbatim; the fallback
    // covers a payload that somehow arrived without one.
    detail: status.reason ?? 'No check has run yet.',
    showLink: false,
    tone: 'muted',
  }
}

/** "Checked just now" / "Checked 3 hours ago" / "" when we have no stamp.
 *
 *  A verdict with no age is a verdict pretending to be live, so every 'current' answer carries
 *  one — that is what makes a day-old "up to date" honest rather than misleading.
 */
export function asOf(checkedAt: string | null, now: Date = new Date()): string {
  if (!checkedAt) return ''
  const then = new Date(checkedAt)
  if (Number.isNaN(then.getTime())) return ''
  const minutes = Math.floor((now.getTime() - then.getTime()) / 60000)
  if (minutes < 1) return 'Checked just now.'
  if (minutes < 60) return `Checked ${minutes} minute${minutes === 1 ? '' : 's'} ago.`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `Checked ${hours} hour${hours === 1 ? '' : 's'} ago.`
  const days = Math.floor(hours / 24)
  return `Checked ${days} day${days === 1 ? '' : 's'} ago.`
}

/** Whether the shell should surface a banner outside Settings.
 *
 *  Only a confirmed newer release earns interrupting the user. 'unknown' deliberately does not:
 *  a machine that is simply offline would otherwise nag forever about a check it cannot run,
 *  which is friction with no action attached to it (the "inform, don't block" house rule).
 */
export function shouldNotify(status: UpdateStatus): boolean {
  return status.state === 'update_available' && Boolean(status.latest_version)
}

/** The reason shown when *Check now* never reached the engine (KI-100) and there is no shell to
 *  make the check instead (a browser). */
export const ENGINE_UNREACHABLE = 'The engine did not answer, so no check ran. Try again once it has started.'

/** The status to show after a check whose request failed before the engine answered.
 *
 *  The last verdict must not stay on screen: a green "up to date" above a failed press reads as
 *  "still up to date" (KI-100). So the shown state becomes 'unknown' with the reason, keeping
 *  what the previous status knew that is still true (the version, the last completed check's
 *  stamp, the auto-check setting).
 */
export function unreachableStatus(previous: UpdateStatus | null): UpdateStatus {
  return {
    state: 'unknown',
    current_version: previous?.current_version ?? '',
    latest_version: null,
    release_url: previous?.release_url ?? '',
    checked_at: previous?.checked_at ?? null,
    reason: ENGINE_UNREACHABLE,
    auto_check_enabled: previous?.auto_check_enabled ?? false,
  }
}

/** What Updates says before any status has been read (KI-106).
 *
 *  The window knows its own version without the engine, so it is shown; whether a newer one
 *  exists is not known, and the sentence says what it waits for rather than guessing.
 */
export function noStatusYet(version: string | null, engineReady: boolean): UpdateSentence {
  const waits = engineReady
    ? 'Whether a newer version exists is known after the first check.'
    : 'Whether a newer version exists is known once the engine has started.'
  return {
    headline: version ? `Provenote ${version}` : 'Provenote: version unknown',
    detail: waits,
    showLink: false,
    tone: 'muted',
  }
}
