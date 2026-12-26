// Tests for the Settings window's pages and its search.
//
// Three things are worth guarding rather than eyeballing. The landing page is the one decision that
// can strand a first-run user (ADR-034: on a fresh install the setup checklist is the only page that
// matters); a search result must lead to a row that exists; and the icon names are the one field
// whose typo `svelte-check` catches only if the literal types survive `as const`.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import { readFileSync, readdirSync } from 'node:fs'

import {
  SETTINGS_SECTIONS,
  SETTING_ENTRIES,
  findSettings,
  initialSection,
  sectionBadge,
  sectionGroups,
  stepLink,
} from './sections.ts'

test('each Getting started row links to its page, under the page\'s own name', () => {
  assert.deepEqual(stepLink('provider'), { section: 'models', label: 'Provider & model →' })
  assert.deepEqual(stepLink('documents'), { section: 'documents', label: 'Documents →' })
  assert.equal(stepLink('something-new'), null)
})

test('a fresh install lands on the setup checklist', () => {
  assert.equal(initialSection(2), 'setup')
  assert.equal(initialSection(1), 'setup')
})

test('a finished install lands on Documents, not on a checklist with nothing left to do', () => {
  assert.equal(initialSection(0), 'documents')
})

test('a run in flight lands on Documents, even with setup steps left', () => {
  // A first run is the case that matters: setup is still incomplete while it runs, so reopening
  // Settings mid-run would land on a page that does not show the run.
  assert.equal(initialSection(2, true), 'documents')
  assert.equal(initialSection(0, true), 'documents')
})

test('the setup badge counts outstanding steps and disappears when there are none', () => {
  assert.equal(sectionBadge('setup', 3), '3')
  assert.equal(sectionBadge('setup', 0), null)
})

test('no other page carries a badge', () => {
  for (const s of SETTINGS_SECTIONS) {
    if (s.id === 'setup') continue
    assert.equal(sectionBadge(s.id, 3), null, `${s.id} should not badge`)
  }
})

test('every page is complete, unique, and reachable as a landing page', () => {
  const ids = SETTINGS_SECTIONS.map((s) => s.id)
  assert.equal(new Set(ids).size, ids.length, 'duplicate category id')
  for (const s of SETTINGS_SECTIONS) {
    assert.ok(s.label.length > 0, `${s.id} has no label`)
    assert.ok(s.icon.length > 0, `${s.id} has no icon`)
    // The blurb is the category's own explanation of itself; an empty one silently turns the
    // rail back into a list of bare words, which is the thing the categories replaced.
    assert.ok(s.blurb.length > 0, `${s.id} has no blurb`)
  }
  // Both landing choices must name a category that actually exists.
  assert.ok(ids.includes(initialSection(0)))
  assert.ok(ids.includes(initialSection(1)))
})

test('the list draws every page once, and a group is one block', () => {
  const groups = sectionGroups()
  assert.deepEqual(groups.flatMap((g) => g.sections.map((s) => s.id)), SETTINGS_SECTIONS.map((s) => s.id))
  const names = groups.map((g) => g.group)
  assert.equal(new Set(names).size, names.length, 'a group is split in two')
})

test('search finds a setting by its name, by another word for it, and by its page', () => {
  assert.equal(findSettings('theme')[0].anchor, 'theme')
  assert.equal(findSettings('dark')[0].anchor, 'theme')
  assert.ok(findSettings('api key').some((e) => e.page === 'models'))
  assert.ok(findSettings('KEY').some((e) => e.page === 'models'))
  assert.deepEqual(new Set(findSettings('updates').map((e) => e.page)), new Set(['updates']))
})

test('letter spacing is a part of Documents, and its old doors lead there', () => {
  // It was a page of its own, empty for most people (walk of 2026-12-22).
  assert.deepEqual(
    findSettings('letter spacing').map((e) => [e.page, e.anchor]),
    [['documents', 'spacing']],
  )
  const page = readFileSync(new URL('../../screens/document-page/DocumentPage.svelte', import.meta.url), 'utf-8')
  assert.match(page, /settingsSection = 'documents'\s+shell\.settingsAnchor = 'spacing'/)
})

test('search: a name match comes first, every word must match, and nothing typed finds nothing', () => {
  assert.equal(findSettings('disk')[0].anchor, 'disk')
  assert.deepEqual(findSettings('dark zebra'), [])
  assert.deepEqual(findSettings('   '), [])
})

test('every search result leads to a row the window draws, and every page can be found', () => {
  const dir = new URL('../../screens/settings/', import.meta.url)
  const drawn = readdirSync(dir)
    .map((f) => readFileSync(new URL(f, dir), 'utf-8'))
    .join('\n')
  for (const e of SETTING_ENTRIES) {
    assert.ok(drawn.includes(`data-set="${e.anchor}"`), `no row has data-set="${e.anchor}"`)
  }
  const anchors = SETTING_ENTRIES.map((e) => e.anchor)
  assert.equal(new Set(anchors).size, anchors.length, 'two entries share an anchor')
  for (const s of SETTINGS_SECTIONS) {
    if (s.id === 'setup') continue // a checklist, not settings
    assert.ok(SETTING_ENTRIES.some((e) => e.page === s.id), `${s.id} cannot be searched`)
  }
})
