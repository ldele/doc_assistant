<script lang="ts">
  // Settings > Updates (ADR-044): notification only, nothing is ever downloaded or installed. The
  // window loads the status when it opens and holds the check's state, which it keeps while
  // another page shows.
  //
  // The switch governs the *automatic* daily check; *Check now* always runs, because a press is
  // its own consent and gating it would leave a person who declined background traffic with no
  // way to find out whether they are current.
  import type { UpdateStatus } from '../../lib/core/types'
  import { checkForUpdate, setAutoUpdateCheck } from '../../lib/core/api'
  import { RELEASES_PAGE, describeUpdate, noStatusYet, unreachableStatus } from '../../lib/settings/updates'
  import { shell } from '../../lib/shell/shell.svelte'
  import { tooltip } from '../../lib/shell/tooltip'
  import { appVersion, isTauri, openReleasePage, shellUpdateCheck } from '../../lib/core/tauri'

  let {
    update = $bindable(),
    updateBusy = $bindable(),
    updateError = $bindable(),
  }: {
    /** The update status, or null until the first read. Never guessed: an assumed "up to date" is
     *  the failure this page must not have. */
    update: UpdateStatus | null
    updateBusy: boolean
    updateError: string | null
  } = $props()

  // KI-106: while nothing answers yet, what waits says so instead of drawing a state it does not
  // know. The check needs the engine or the shell, which makes it when no engine answers (ADR-062
  // choice 2), and not the library. In a browser it waits only while the engine *starts*: one that
  // went down after starting keeps *Check now* pressable, so a press replaces the last verdict
  // with *Couldn't check* (KI-100).
  const engineStarting = $derived(shell.status === 'connecting' && !shell.opening && !isTauri())
  let version = $state<string | null>(null)
  void appVersion().then((v) => (version = v))

  const line = $derived(update ? describeUpdate(update) : noStatusYet(version, !engineStarting))

  // A failed *check* is not an error to show in red: it comes back as state 'unknown' with a
  // reason, and a request that never reaches the engine replaces the shown verdict with
  // 'unknown', so the last "up to date" cannot stand above a failed press (KI-100).
  async function runUpdateCheck(): Promise<void> {
    if (updateBusy) return
    updateBusy = true
    updateError = null
    try {
      update = await checkForUpdate()
    } catch {
      update = await checkWithoutEngine()
    } finally {
      updateBusy = false
    }
  }

  async function checkWithoutEngine(): Promise<UpdateStatus> {
    const auto_check_enabled = update?.auto_check_enabled ?? false
    try {
      const found = await shellUpdateCheck()
      if (found) return { ...found, auto_check_enabled }
    } catch {
      // The shell could not either: said below, never as "up to date".
    }
    return unreachableStatus(update)
  }

  // KI-105: a link opens nothing in the window, so the shell opens the page. A failure says so
  // and names the address, which can still be copied into a browser by hand.
  async function openRelease(url: string): Promise<void> {
    updateError = null
    try {
      await openReleasePage(url)
    } catch (e) {
      updateError = `Couldn't open the browser (${e instanceof Error ? e.message : String(e)}). The page is ${url}`
    }
  }

  async function applyAutoCheck(el: HTMLInputElement): Promise<void> {
    if (updateBusy) return
    const enabled = el.checked
    updateBusy = true
    updateError = null
    try {
      update = await setAutoUpdateCheck(enabled)
      // Turning it on should answer the question it implies, not wait a day to do it.
      if (enabled) update = await checkForUpdate()
    } catch (e) {
      updateError = `Couldn't save that: ${e instanceof Error ? e.message : String(e)}`
    } finally {
      el.checked = update?.auto_check_enabled ?? false
      updateBusy = false
    }
  }
</script>

<div class="set-box">
  <div class="set-row" data-set="version">
    <div class="set-what" aria-live="polite">
      <strong class="set-name" class:ok={line.tone === 'ok'}>{line.headline}</strong>
      <p class="set-hint">{line.detail}</p>
      {#if updateError}<p class="set-err" role="alert">{updateError}</p>{/if}
    </div>
    <div class="set-control">
      {#if update && line.showLink}
        {@const pageUrl = update.release_url}
        <button
          class="btn btn-primary"
          type="button"
          onclick={() => void openRelease(pageUrl)}
          use:tooltip={'Open the release page in your browser'}
        >
          Open the release page
        </button>
      {:else}
        <button class="btn" type="button" onclick={() => void openRelease(RELEASES_PAGE)} use:tooltip={'Open the page with every version in your browser'}>
          Releases page
        </button>
      {/if}
      <button
        class="btn"
        onclick={runUpdateCheck}
        disabled={updateBusy || engineStarting}
        type="button"
        use:tooltip={engineStarting ? 'Waits for the engine, which is still starting' : 'Look for a newer version now'}
      >
        {updateBusy ? 'Checking…' : 'Check now'}
      </button>
    </div>
  </div>
  <div class="set-row" data-set="auto-check">
    <div class="set-what">
      <label class="set-name" for="auto-check">Check for updates automatically</label>
      <p class="set-hint">
        Once a day, Provenote asks GitHub for the latest release version. Nothing about you or your
        documents is sent: no queries, no titles, no identifier.
      </p>
      {#if update === null}
        <p class="set-hint">This setting is shown once the engine has started.</p>
      {/if}
    </div>
    <input
      id="auto-check"
      class="set-switch"
      type="checkbox"
      checked={update?.auto_check_enabled ?? false}
      disabled={updateBusy || update === null}
      onchange={(e) => void applyAutoCheck(e.currentTarget)}
    />
  </div>
</div>

<style>
  .ok {
    color: var(--ok-fg);
  }
</style>
