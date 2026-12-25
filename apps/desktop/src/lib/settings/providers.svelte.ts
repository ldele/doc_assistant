// Settings > Provider & model: the page's state and the request behind each button. The page is a
// card (the provider answering now) and a list of the others, and a provider moves from one to the
// other when it is chosen, so what it was told and what was typed for it cannot live in either: one
// desk holds them, made with the page and gone with it (a typed key never outlives the page).
//
// The verdicts are the backend's (`GET /api/setup`, ADR-034); nothing here decides who is ready.
import type { ProviderReadiness, SetupState } from '../core/types/setup'
import {
  clearProviderKey,
  fetchProviderModels,
  getSetup,
  removeServer,
  saveProviderKey,
  setAnswering,
  setNotBilled,
  testServer,
} from '../core/api'
import { shell } from '../shell/shell.svelte'
import { keyRefusal, modelForProvider } from './setup'

/** The form for a server not saved yet: a row of its own at the end of the list. */
export const NEW_SERVER = 'new-server'

export interface Note {
  kind: 'ok' | 'warn' | 'err'
  text: string
}

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export class ProviderDesk {
  setup = $state<SetupState | null>(null)
  loadError = $state<string | null>(null)
  // True while the probe is out. The page draws from local state first (`probe=false`) and fills
  // in the probe's verdict after: with nothing listening, it takes seconds.
  probing = $state(false)
  /** The provider whose row is open; `NEW_SERVER` for the one being added. */
  picked = $state<string | null>(null)
  /** The model box of each provider, by id. Free text over the server's list. */
  models = $state<Record<string, string>>({})
  /** One result line per provider, drawn with that provider's own controls. */
  notes = $state<Record<string, Note | null>>({})
  /** What is typed in each key box, and in each server's form. */
  keys = $state<Record<string, string>>({})
  servers = $state<Record<string, { name: string; address: string; key: string }>>({})
  busy = $state(false)
  /** The provider whose model list is being fetched. */
  listing = $state<string | null>(null)
  /** Which button's request is out, so only that button says it is working (`busy` disables all). */
  working = $state<'key' | 'connect' | null>(null)
  // Set once the user saves a Claude key in this session: the only way to know a .env key is
  // shadowing what they just typed (the backend reports which source wins, not that both exist).
  savedHere = $state(false)
  // Removing a key or a server is a danger action: red, named, and confirmed first (ADR-063
  // choices 1 and 4). What waits on the confirm, or null.
  confirmRemove = $state<{ what: 'key' | 'server'; p: ProviderReadiness } | null>(null)

  /** Its models were just listed, or it only moved to the card: opening it does not ask again. */
  #listed = new Set<string>()
  #onChanged: () => void

  /** `onChanged` re-pulls /api/settings, so the status bar and Retrieval agree with a switch. */
  constructor(onChanged: () => void) {
    this.#onChanged = onChanged
  }

  get active(): ProviderReadiness | null {
    return this.setup?.providers.find((p) => p.id === this.setup?.active_provider) ?? null
  }

  show(state: SetupState): void {
    this.setup = state
    this.loadError = null
    // Seed each model box with a model its provider can serve; only an empty box is filled, so a
    // refresh never undoes typing. Ollama's is re-seeded when its pick is not installed: offering
    // a model the server does not have would fail on the next question.
    for (const p of state.providers) {
      const mine = state.active_provider === p.id ? state.active_model : ''
      if (p.id === 'ollama') {
        this.models[p.id] = modelForProvider('ollama', this.models[p.id] || mine, [...p.models])
      } else if (!this.models[p.id]) {
        this.models[p.id] = modelForProvider(p.id, mine, [...p.models])
      }
    }
  }

  async refresh(probe = true): Promise<void> {
    this.probing = probe // before the first read, so nothing starts a second one beside it
    try {
      if (probe && this.setup === null) {
        // Local state first, in well under a second; the probe's verdict replaces it below.
        this.show(await getSetup(false))
      }
      const state = await getSetup(probe)
      this.show(state)
      // A check that finds a server back has to reach the page list's badge and the chat banner too.
      if (probe) shell.setup = state
    } catch (e) {
      this.loadError = message(e)
    } finally {
      this.probing = false
    }
  }

  say(id: string, kind: Note['kind'], text: string): void {
    this.notes[id] = { kind, text }
  }

  /** A provider's controls come on screen: ask its server for its models (ADR-060, choice 8), never
   *  per settings read, never in the background. Ollama's list comes with the probe, and a provider
   *  with no key yet has nothing to ask with. */
  opened(id: string): void {
    this.keys[id] = ''
    const p = this.setup?.providers.find((x) => x.id === id)
    if (p?.kind === 'server') this.servers[id] = { name: p.name, address: p.address, key: '' }
    if (id === NEW_SERVER) this.servers[id] = { name: '', address: '', key: '' }
    const known = this.#listed.delete(id)
    if (p && !known && p.kind !== 'ollama' && p.configured) void this.listModels(id)
  }

  async listModels(id: string): Promise<void> {
    this.listing = id
    try {
      const result = await fetchProviderModels(id)
      this.show(await getSetup(false))
      if (result.status !== 'ok' && result.detail) this.say(id, 'warn', result.detail)
    } catch (e) {
      this.say(id, 'err', message(e))
    } finally {
      this.listing = null
    }
  }

  async saveKey(p: ProviderReadiness): Promise<void> {
    const key = (this.keys[p.id] ?? '').trim()
    if (!key || this.busy) return
    this.busy = true
    this.working = 'key'
    this.notes[p.id] = null
    try {
      const result = await saveProviderKey(p.id, key)
      this.show(result.setup)
      if (p.kind === 'claude') this.savedHere = true
      this.keys[p.id] = '' // never leave key material sitting in a form field
      if (result.verification === 'ok') {
        this.say(p.id, 'ok', 'Key saved and accepted.')
      } else {
        // Stored but unverifiable (offline / proxy). Saying "saved" alone would over-promise.
        this.say(p.id, 'warn', `Key saved, but it could not be checked: ${result.detail}`)
      }
      this.#onChanged()
      if (p.kind === 'claude') await this.listModels(p.id)
    } catch (e) {
      this.say(p.id, 'err', keyRefusal(p.name, message(e)))
    } finally {
      this.busy = false
      this.working = null
    }
  }

  async connect(p: ProviderReadiness | null): Promise<void> {
    const card = p?.id ?? NEW_SERVER
    const form = this.servers[card]
    if (this.busy || !form?.name.trim() || !form.address.trim()) return
    this.busy = true
    this.working = 'connect'
    this.notes[card] = null
    try {
      const result = await testServer({
        id: p?.id ?? null,
        name: form.name.trim(),
        address: form.address.trim(),
        key: form.key.trim() || null,
      })
      form.key = '' // never leave key material sitting in a form field
      const found = result.listing
      const count = `${found.models.length} model${found.models.length === 1 ? '' : 's'} found`
      if (found.status === 'ok') this.say(result.id, 'ok', `Reached it. ${count}.`)
      else this.say(result.id, 'warn', `Saved. ${found.detail}`)
      if (!p) this.#listed.add(result.id)
      this.show(result.setup)
      this.models[result.id] = modelForProvider(result.id, this.models[result.id] ?? '', found.models)
      if (result.id !== result.setup.active_provider) this.picked = result.id
      this.#onChanged()
    } catch (e) {
      this.say(card, 'err', message(e))
    } finally {
      this.busy = false
      this.working = null
    }
  }

  async remove(what: 'key' | 'server', p: ProviderReadiness): Promise<void> {
    if (this.busy) return
    this.busy = true
    this.notes[p.id] = null
    try {
      if (what === 'key') {
        this.show(await clearProviderKey(p.id))
        this.savedHere = false
        this.say(p.id, 'ok', 'Key removed from this app.')
      } else {
        this.show(await removeServer(p.id))
        this.picked = null
      }
      this.#onChanged()
    } catch (e) {
      this.say(p.id, 'err', message(e))
    } finally {
      this.busy = false
    }
  }

  async tick(p: ProviderReadiness, notBilled: boolean): Promise<void> {
    if (this.busy) return
    this.busy = true
    try {
      this.show(await setNotBilled(p.id, notBilled))
      this.#onChanged()
    } catch (e) {
      this.say(p.id, 'err', message(e))
    } finally {
      this.busy = false
    }
  }

  /** Answer with this provider and the model in its box. True once the engine took it. */
  async use(p: ProviderReadiness): Promise<boolean> {
    const model = (this.models[p.id] ?? '').trim()
    if (this.busy || !model) return false
    this.busy = true
    this.notes[p.id] = null
    try {
      // The card follows at once from local facts; the probe's verdict comes after.
      const chosen = await setAnswering(p.id, model)
      this.say(p.id, 'ok', `Answers now come from ${p.name} / ${model}.`)
      if (this.picked === p.id) this.#listed.add(p.id)
      this.picked = null
      this.#onChanged()
      this.probing = true
      this.show(chosen)
      void this.refresh()
      return true
    } catch (e) {
      this.say(p.id, 'err', message(e))
      return false
    } finally {
      this.busy = false
    }
  }
}
