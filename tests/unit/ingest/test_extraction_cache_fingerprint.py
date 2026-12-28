"""The extraction cache invalidates when the EXTRACTOR changes, not just the source file (KI-40).

Freshness used to compare mtimes only, so every extraction improvement this project shipped was
invisible to anyone who had already ingested — KI-14, KI-29 and the 2026-08-07 text-layer fallback
all had that hole. These pin the fix and, more importantly, pin the *reasons* each component of the
fingerprint is in it: each one below corresponds to a way the cache could otherwise go quietly
stale.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from doc_assistant.ingest import cache as cache_mod
from doc_assistant.ingest.cache import (
    _fingerprint_path,
    extraction_fingerprint,
    is_cache_fresh,
)


@pytest.fixture(autouse=True)
def _clear_fingerprint_cache():
    """`extraction_fingerprint` is lru_cached for the process; these tests move its inputs."""
    extraction_fingerprint.cache_clear()
    yield
    extraction_fingerprint.cache_clear()


def _write_pair(tmp_path: Path, *, fingerprint: str | None) -> tuple[Path, Path]:
    """A source file and a cache entry newer than it, optionally fingerprinted."""
    original = tmp_path / "paper.pdf"
    original.write_bytes(b"%PDF-1.4 fake")
    cached = tmp_path / "paper.md"
    cached.write_text("# extracted", encoding="utf-8")
    if fingerprint is not None:
        _fingerprint_path(cached).write_text(fingerprint, encoding="utf-8")
    return original, cached


def test_matching_fingerprint_is_fresh(tmp_path: Path) -> None:
    original, cached = _write_pair(tmp_path, fingerprint=extraction_fingerprint(".pdf"))
    assert is_cache_fresh(original, cached) is True


def test_a_cache_with_no_fingerprint_is_stale(tmp_path: Path) -> None:
    """Caches written before this existed hold output no current version would produce.

    Treating them as fresh would preserve exactly the bug KI-40 describes — the upgrade would be
    silently inert for every existing library."""
    original, cached = _write_pair(tmp_path, fingerprint=None)
    assert is_cache_fresh(original, cached) is False


def test_a_different_fingerprint_is_stale(tmp_path: Path) -> None:
    original, cached = _write_pair(tmp_path, fingerprint="0000000000000000")
    assert is_cache_fresh(original, cached) is False


def test_source_newer_than_cache_still_wins(tmp_path: Path) -> None:
    """The original mtime rule must survive: a fingerprint match cannot vouch for stale content."""
    original, cached = _write_pair(tmp_path, fingerprint=extraction_fingerprint(".pdf"))
    import os
    import time

    future = time.time() + 60
    os.utime(original, (future, future))
    assert is_cache_fresh(original, cached) is False


def test_changing_a_tunable_changes_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Module-level constants are referenced by NAME, so their values never reach `co_code`.

    `_TEXT_LAYER_KEPT_MIN` is exactly such a knob and it changes extraction output, so it has to be
    hashed explicitly — bytecode hashing alone would miss it."""
    from doc_assistant.ingest import extractors

    before = extraction_fingerprint(".pdf")
    extraction_fingerprint.cache_clear()
    monkeypatch.setattr(extractors, "_TEXT_LAYER_KEPT_MIN", 0.9)
    assert extraction_fingerprint(".pdf") != before


def test_changing_the_selected_extractor_changes_the_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = extraction_fingerprint(".pdf")
    extraction_fingerprint.cache_clear()
    monkeypatch.setattr(cache_mod.config, "PDF_EXTRACTOR", "something-else")
    assert extraction_fingerprint(".pdf") != before


def test_changing_extractor_logic_changes_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bump-free half: editing an extractor must invalidate without touching a constant."""
    from doc_assistant.ingest import extractors

    before = extraction_fingerprint(".pdf")
    extraction_fingerprint.cache_clear()

    def _different(md: str) -> str:
        return md + "changed"

    monkeypatch.setattr(extractors, "strip_image_placeholders", _different)
    assert extraction_fingerprint(".pdf") != before


def test_fingerprint_is_stable_across_calls() -> None:
    """It keys a cache; an unstable value would re-extract the library on every run."""
    a = extraction_fingerprint(".pdf")
    extraction_fingerprint.cache_clear()
    assert extraction_fingerprint(".pdf") == a


def test_fingerprint_path_is_a_sibling_not_a_header(tmp_path: Path) -> None:
    """The .md bytes ARE the document text and are hashed into doc_hash — a header inside it would
    change every document's identity."""
    cached = tmp_path / "paper.md"
    fp = _fingerprint_path(cached)
    assert fp.parent == cached.parent
    assert fp.name == "paper.md.fp"


# ============================================================
# Cache paths for referenced files (ADR-046, AD3b).
# ============================================================


def test_a_library_file_keeps_the_mirror_cache_layout(tmp_path, monkeypatch):
    """The path every already-extracted document depends on. Changing it re-extracts the corpus."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    got = get_cache_path(tmp_path / "sources" / "a" / "b.pdf")
    assert got == tmp_path / "cache" / "a" / "b.md"


def test_two_files_with_one_name_and_two_formats_get_two_caches(tmp_path, monkeypatch):
    """KI-116: `paper.html` and `paper.txt` both wrote `cache/paper.md`, so the last one read won.

    The walk of 2026-12-19 gave an HTML file the authors of the text file beside it. A PDF and any
    other format, or any two formats, must each get their own entry.
    """
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path
    from doc_assistant.ingest.extractors import SUPPORTED_EXTENSIONS

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    paths = [get_cache_path(tmp_path / "sources" / f"paper{ext}") for ext in SUPPORTED_EXTENSIONS]
    assert len(set(paths)) == len(SUPPORTED_EXTENSIONS)
    assert get_cache_path(tmp_path / "sources" / "paper.html").name == "paper.html.md"
    assert get_cache_path(tmp_path / "sources" / "a" / "paper.txt") == (
        tmp_path / "cache" / "a" / "paper.txt.md"
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("paper.pdf", "paper.md"),  # the markdown file's cache is paper.md.md
        ("notes.md.pdf", "notes.md"),  # a PDF whose name ends like another format's file
        ("x.html.pdf", "x.html"),
        ("paper.htm", "paper.html"),
        ("Paper.PDF", "paper.txt"),
    ],
)
def test_no_two_file_names_share_a_cache_entry(first, second, tmp_path, monkeypatch):
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    assert get_cache_path(tmp_path / "sources" / first) != get_cache_path(
        tmp_path / "sources" / second
    )


@pytest.mark.parametrize("name", ["b.pdf", "B.PDF", "smith 2020.v2.pdf", "notes.pdf.pdf"])
def test_a_pdf_keeps_the_cache_path_it_always_had(name, tmp_path, monkeypatch):
    """No PDF is re-read for KI-116, except one whose name ends like another format's file."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    got = get_cache_path(tmp_path / "sources" / name)
    assert got == tmp_path / "cache" / Path(name).with_suffix(".md")


def test_a_file_beside_its_namesake_stays_fresh_and_keeps_its_own_text(tmp_path, monkeypatch):
    """KI-116 end to end: both read, both fresh, each cache holding its own file's text."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path, is_cache_fresh, load_or_extract

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    (tmp_path / "sources").mkdir()
    html = tmp_path / "sources" / "fresh.html"
    txt = tmp_path / "sources" / "fresh.txt"
    html.write_text("<html><body><p>Words from the web page.</p></body></html>", encoding="utf-8")
    txt.write_text("Words from the text file.", encoding="utf-8")

    load_or_extract(html)
    load_or_extract(txt)

    assert "web page" in get_cache_path(html).read_text(encoding="utf-8")
    assert "text file" in get_cache_path(txt).read_text(encoding="utf-8")
    assert is_cache_fresh(html, get_cache_path(html))
    assert is_cache_fresh(txt, get_cache_path(txt))


def test_a_stored_path_from_another_computer_never_finds_a_namesakes_text(tmp_path, monkeypatch):
    """A last step that looked up `<stem>.md` gave `paper.html` the text of `paper.pdf`."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import locate_cache

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "paper.md").write_text("the PDF's text", encoding="utf-8")

    assert locate_cache(None, r"D:\elsewhere\paper.html") is None
    assert locate_cache(None, r"D:\elsewhere\paper.pdf") == tmp_path / "cache" / "paper.md"
    (tmp_path / "cache" / "paper.html.md").write_text("the web page", encoding="utf-8")
    assert locate_cache(None, r"D:\elsewhere\paper.html") == tmp_path / "cache" / "paper.html.md"


def test_a_referenced_file_outside_the_library_still_resolves(tmp_path, monkeypatch):
    """AD3b regression guard: this raised ValueError, so a referenced file could not be ingested.

    `get_cache_path` is called unguarded on the ingest path, so the crash was not hypothetical —
    and `registry._cache_is_fresh` swallowed the same error, which made every referenced file read
    `new` forever.
    """
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    got = get_cache_path(tmp_path / "zotero" / "theirs.pdf")
    assert (tmp_path / "cache") in got.parents
    assert got.name == "theirs.md"
    assert got.suffix == ".md"


def test_the_same_referenced_file_always_resolves_to_the_same_entry(tmp_path, monkeypatch):
    """Otherwise the cache never hits and every listing re-extracts."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    one = get_cache_path(tmp_path / "zotero" / "theirs.pdf")
    two = get_cache_path(tmp_path / "zotero" / "theirs.pdf")
    assert one == two


def test_same_name_in_two_folders_does_not_collide(tmp_path, monkeypatch):
    """Two papers may share a filename; one cache entry for both would serve the wrong text."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    a = get_cache_path(tmp_path / "zotero" / "paper.pdf")
    b = get_cache_path(tmp_path / "dropbox" / "paper.pdf")
    assert a != b


def test_a_referenced_cache_entry_can_go_stale_like_any_other(tmp_path, monkeypatch):
    """The freshness contract must not quietly differ by root — it decides re-extraction."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path, is_cache_fresh, write_cache

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    src = tmp_path / "zotero" / "theirs.html"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("<html><body><p>x</p></body></html>", encoding="utf-8")

    cached = get_cache_path(src)
    cached.parent.mkdir(parents=True, exist_ok=True)
    write_cache(cached, "# x", source=src)
    assert is_cache_fresh(src, cached), "a just-written cache is fresh"

    os.utime(src, (cached.stat().st_mtime + 10, cached.stat().st_mtime + 10))
    assert not is_cache_fresh(src, cached), "a newer source must invalidate it"


# ============================================================
# Per-format scoping (KI-48). Two failure modes, opposite directions:
# under-invalidating serves text no current version would produce (KI-40 again), while
# over-invalidating re-extracts a corpus for a change that could not have touched it.
# ============================================================

_FORMATS = (".pdf", ".epub", ".html", ".docx", ".rtf", ".odt", ".txt")


def _fingerprints() -> dict[str, str]:
    from doc_assistant.ingest.cache import extraction_fingerprint

    extraction_fingerprint.cache_clear()
    return {suffix: extraction_fingerprint(suffix) for suffix in _FORMATS}


def test_every_format_has_its_own_identity():
    """If two formats share a fingerprint, one of them is invalidated by the other's changes."""
    fps = _fingerprints()
    assert len(set(fps.values())) == len(_FORMATS), fps


def test_a_change_to_a_formats_entry_point_moves_only_that_format(monkeypatch):
    """The KI-40 reintroduction guard, rewritten so it can actually fail.

    It used to hand `_extraction_closure` the entry point as a *seed* and then assert the seed
    came back in the result — which every seed does, unconditionally, by construction. The
    tautology hid the invariant it was named for: that a format's own extractor is hashed into
    that format's fingerprint, and into no other's.

    Stated behaviourally instead. Every non-PDF format is dispatched through the `_EXTRACTORS`
    dict, a *runtime* lookup a static walk cannot follow, so without the seeds `extract_epub` is
    unreachable from `extract_to_markdown` and an EPUB fix would not invalidate one EPUB cache.
    Measured before the seeds existed: the `.epub` closure held two functions and neither was
    `extract_epub`.
    """
    from doc_assistant.ingest import extractors

    # Formats sharing one entry function move together, and that is correct — `.html` and `.htm`
    # are both `extract_html`. Grouped so "the others" means the ones that genuinely differ.
    by_entry: dict[str, list[str]] = {}
    for suffix in _FORMATS:
        entry = extractors._EXTRACTORS.get(suffix)
        by_entry.setdefault(entry.__name__ if entry else "extract_pdf_pymupdf", []).append(suffix)

    for name, owned in by_entry.items():
        before = _fingerprints()
        original = getattr(extractors, name)

        def patched(*args, _o=original, **kwargs):
            return _o(*args, **kwargs)

        # Impersonate the function it replaces, so this models *editing that extractor* rather
        # than rebinding the name to something foreign. Without it the closure records the
        # wrapper's own `__name__`, the hashing loop's `getattr(extractors, name)` misses, and
        # the whole thing falls back to the module-wide fingerprint — which moves every format
        # and would make this test pass for the wrong reason.
        patched.__name__ = name
        patched.__qualname__ = name
        patched.__module__ = extractors.__name__

        monkeypatch.setattr(extractors, name, patched)
        after = _fingerprints()
        monkeypatch.undo()

        for suffix in owned:
            assert after[suffix] != before[suffix], (
                f"{suffix}: a change to its own entry point {name} left its fingerprint alone — "
                "that cache would serve text no current version produces (KI-40)"
            )
        for suffix in _FORMATS:
            if suffix not in owned:
                assert after[suffix] == before[suffix], (
                    f"{suffix} was invalidated by a change to {name}, which it does not run"
                )


def test_changing_one_formats_helper_leaves_the_others_alone(monkeypatch):
    """The whole point of KI-48: an EPUB/HTML fix must not re-extract 97 PDFs."""
    from doc_assistant.ingest import extractors

    before = _fingerprints()
    original = extractors._soup_to_markdown

    def patched(soup):
        return original(soup) + ""

    monkeypatch.setattr(extractors, "_soup_to_markdown", patched)
    after = _fingerprints()

    assert after[".epub"] != before[".epub"], "EPUB uses the helper and must notice"
    assert after[".html"] != before[".html"], "HTML uses the helper and must notice"
    for untouched in (".pdf", ".docx", ".rtf", ".odt", ".txt"):
        assert after[untouched] == before[untouched], f"{untouched} does not use it"


def test_a_pdf_only_tunable_moves_only_pdf(monkeypatch):
    """`_TEXT_LAYER_KEPT_MIN` is referenced by name, so its VALUE never reaches co_code."""
    from doc_assistant.ingest import extractors

    before = _fingerprints()
    monkeypatch.setattr(extractors, "_TEXT_LAYER_KEPT_MIN", 0.75)
    after = _fingerprints()

    assert after[".pdf"] != before[".pdf"]
    for untouched in (".epub", ".html", ".docx", ".rtf", ".odt", ".txt"):
        assert after[untouched] == before[untouched]


def test_a_shared_exit_step_moves_every_format(monkeypatch):
    """`strip_image_placeholders` runs for all of them, so narrowing must not lose it (KI-14)."""
    from doc_assistant.ingest import extractors

    before = _fingerprints()
    original = extractors.strip_image_placeholders

    def patched(md):
        return original(md)

    monkeypatch.setattr(extractors, "strip_image_placeholders", patched)
    after = _fingerprints()

    for suffix in _FORMATS:
        assert after[suffix] != before[suffix], f"{suffix} missed a change to the shared exit"


def test_the_fingerprint_does_not_embed_a_memory_address():
    """Determinism across processes. `_EXTRACTORS` reprs its functions **with their addresses**,
    so hashing that repr would give a different answer every run and no cache would ever read
    fresh again. Caught by measurement, not review."""
    from doc_assistant.ingest import extractors
    from doc_assistant.ingest.cache import _stable_repr

    rendered = _stable_repr(extractors._EXTRACTORS)
    assert " at 0x" not in rendered and " object at " not in rendered, rendered
    assert _stable_repr(extractors._EXTRACTORS) == rendered, "must be stable within a run too"


def test_a_set_constant_is_hashed_in_sorted_order():
    """A set of strings iterates in a different order in every process (hash randomisation), so
    its plain `repr()` is not an identity. Sorted, it is; a set inside a tuple is sorted too."""
    from doc_assistant.ingest.cache import _stable_repr

    assert _stable_repr(frozenset({"b", "c", "a"})) == "frozenset(['a', 'b', 'c'])"
    assert _stable_repr({"b", "a"}) == "set(['a', 'b'])"
    assert _stable_repr(("x", frozenset({"b", "a"}), 3)) == "('x', frozenset(['a', 'b']), 3)"
    # Everything without a set keeps the text it had, so no stored fingerprint moves.
    assert _stable_repr(("x", 3)) == repr(("x", 3))
    assert _stable_repr(("x",)) == repr(("x",))
    assert _stable_repr([1, "a"]) == repr([1, "a"])


def test_two_equal_sets_in_different_orders_hash_alike():
    """KI-112: `_DOCX_SKIP`, `_ODT_SKIP` and `_NOTE_ROLES` are frozensets of strings, and their
    `repr()` went into the hash, so `.docx`, `.epub`, `.htm`, `.html` and `.odt` got a new
    fingerprint in every process and their caches never read fresh.

    Two processes are slow to start here (the `ingest` import), so the order is forced in one:
    0 and 8 fall in the same slot of a small set, and whichever is inserted first iterates
    first. Measured across two interpreters on 2026-12-14: five formats moved before the fix,
    none after."""
    from doc_assistant.ingest.cache import _stable_repr

    one, other = frozenset([0, 8]), frozenset([8, 0])
    assert one == other
    assert list(one) != list(other), "the two orders this test needs are no longer produced"
    assert _stable_repr(one) == _stable_repr(other)
    assert _stable_repr(("k", one)) == _stable_repr(("k", other))


def test_a_regex_constant_is_hashed_by_its_pattern():
    """The pattern is the part that changes behaviour; `re.compile` objects repr stably anyway,
    but pinning it means a flags-only change is still visible."""
    import re as _re

    from doc_assistant.ingest.cache import _stable_repr

    assert _stable_repr(_re.compile("a+", _re.I)) != _stable_repr(_re.compile("a+"))
    assert _stable_repr(_re.compile("a+")) != _stable_repr(_re.compile("b+"))


def test_scoping_failure_falls_back_to_the_whole_module(monkeypatch):
    """Over-invalidating costs CPU; under-invalidating serves stale text.

    The fallback picks CPU.
    """
    from doc_assistant.ingest import cache as cache_mod

    def boom(*_a, **_k):
        raise RuntimeError("walk exploded")

    monkeypatch.setattr(cache_mod, "_extraction_closure", boom)
    cache_mod.extraction_fingerprint.cache_clear()
    assert cache_mod.extraction_fingerprint(".pdf") == cache_mod._whole_module_fingerprint()
    cache_mod.extraction_fingerprint.cache_clear()


def test_the_cache_pair_round_trips_per_format(tmp_path, monkeypatch):
    """End to end: what `write_cache` records is what `is_cache_fresh` accepts, per format."""
    from doc_assistant import config
    from doc_assistant.ingest.cache import get_cache_path, is_cache_fresh, write_cache

    monkeypatch.setattr(config, "DOCS_PATH", tmp_path / "sources")
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")

    for name in ("a.pdf", "b.epub", "c.html", "d.txt"):
        src = tmp_path / "sources" / name
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"x")
        cached = get_cache_path(src)
        cached.parent.mkdir(parents=True, exist_ok=True)
        write_cache(cached, "# x", source=src)
        assert is_cache_fresh(src, cached), f"{name} must read fresh right after being written"


def test_a_renamed_extractor_does_not_silently_re_extract_the_corpus(monkeypatch):
    """A function whose `__name__` differs from its attribute must not collapse the scope.

    The closure returned function *names*, and the caller then re-resolved each one with
    `getattr(extractors, name)`. For an alias — or any decorator that does not carry
    `functools.wraps` — that lookup raised, the blanket `except` caught it, and the fingerprint
    silently became the **whole-module** one. Safe in direction (it over-invalidates) and
    expensive in fact: a corpus-wide re-extraction, 61 min for 97 documents and ~55 h projected
    at 10,000, triggered by a rename that could not change a single byte of output.

    The tell is precise: under the defect the format's fingerprint *equals* `suffix=None`'s.
    """
    import structlog

    from doc_assistant.ingest import extractors
    from doc_assistant.ingest.cache import extraction_fingerprint

    original = extractors.extract_docx

    def wrapper(*args, **kwargs):
        return original(*args, **kwargs)

    # Deliberately NOT impersonating: `__name__` stays "wrapper" while the attribute is
    # "extract_docx". This is what an alias or a bare decorator looks like.
    wrapper.__module__ = extractors.__name__
    monkeypatch.setattr(extractors, "extract_docx", wrapper)

    with structlog.testing.capture_logs() as logs:
        extraction_fingerprint.cache_clear()
        docx = extraction_fingerprint(".docx")
        whole = extraction_fingerprint(None)

    assert docx != whole, "the scope collapsed to whole-module — every format would re-extract"
    assert not [entry for entry in logs if entry.get("event") == "extraction_fingerprint_fallback"]


def test_the_other_formats_are_untouched_by_a_renamed_extractor(monkeypatch):
    """The complement: a `.docx`-only change must still leave the other six alone."""
    from doc_assistant.ingest import extractors

    before = _fingerprints()
    original = extractors.extract_docx

    def wrapper(*args, **kwargs):
        return original(*args, **kwargs)

    wrapper.__module__ = extractors.__name__
    monkeypatch.setattr(extractors, "extract_docx", wrapper)
    after = _fingerprints()

    assert after[".docx"] != before[".docx"], "its own change must still be noticed"
    for untouched in (".pdf", ".epub", ".html", ".rtf", ".odt", ".txt"):
        assert after[untouched] == before[untouched], f"{untouched} re-extracts for nothing"


# ============================================================
# The app's own version (KI-91). A class defined in `extractors` used to count as a dependency, so
# `doc_assistant=<version>` entered the PDF fingerprint and every release marked every PDF
# *changed*. Such a class is code: its methods are hashed like the module's functions instead.
# ============================================================


def test_no_fingerprint_moves_with_the_app_version(monkeypatch):
    """A release that changes no extraction code must leave every cached text fresh."""
    import doc_assistant

    before = _fingerprints()
    monkeypatch.setattr(doc_assistant, "__version__", "999.0.0", raising=False)
    after = _fingerprints()

    assert after == before, "a version bump alone re-reads documents (KI-91)"


def test_a_change_to_a_method_of_a_class_defined_in_extractors_moves_pdf(monkeypatch):
    """The other direction: walking the class instead of versioning it must not lose its code.

    `_CellTextOfBlocks` is how a table cell keeps a ligature's second letter (KI-64); an edit to
    its `__call__` changes PDF text, so it must invalidate every cached PDF and nothing else.
    """
    from doc_assistant.ingest import extractors

    before = _fingerprints()
    original = extractors._CellTextOfBlocks.__call__

    def patched(self, table_blocks, cell, markdown=False, ocrpage=False):
        return original(self, table_blocks, cell, markdown=markdown, ocrpage=ocrpage)

    # Impersonate a method written in `extractors`, as the entry-point test does for functions.
    patched.__module__ = extractors.__name__
    patched.__qualname__ = "_CellTextOfBlocks.__call__"
    monkeypatch.setattr(extractors._CellTextOfBlocks, "__call__", patched)
    after = _fingerprints()

    assert after[".pdf"] != before[".pdf"], "an edit to the KI-64 cell wrapper went unseen (KI-40)"
    for untouched in (".epub", ".html", ".docx", ".rtf", ".odt", ".txt"):
        assert after[untouched] == before[untouched], f"{untouched} does not run it"


def test_no_fingerprint_moves_when_the_extractors_file_does(monkeypatch):
    """A plain move changed the PDF's: its `__name__` and its logger carry the path (ADR-067)."""
    import structlog

    from doc_assistant.ingest import extractors

    scopes = [None, ".pdf", *extractors._EXTRACTORS]
    before = {s: extraction_fingerprint(s) for s in scopes}
    old, new = extractors.__name__, "doc_assistant.elsewhere.extractors"
    own = [o for o in vars(extractors).values() if getattr(o, "__module__", None) == old]
    methods = [m for c in own if isinstance(c, type) for m in vars(c).values()]
    for obj in own + [m for m in methods if getattr(m, "__module__", None) == old]:
        monkeypatch.setattr(obj, "__module__", new)
    monkeypatch.setattr(extractors, "__name__", new)
    monkeypatch.setattr(extractors, "log", structlog.get_logger(new))
    extraction_fingerprint.cache_clear()
    assert {s: extraction_fingerprint(s) for s in scopes} == before
    # The name the stored fingerprints were made with, spelled so that no rename can rewrite it.
    assert ".".join(("doc_assistant", "extractors")) == cache_mod._EXTRACTORS_IDENTITY


# ============================================================
# What a PDF goes through outside `extractors` (2026-12-27)
# ============================================================


def _compiled(source: str):
    """`f` as it would be compiled from ``source``: two versions of one function to compare."""
    scope: dict = {}
    exec(compile(source, "<version>", "exec"), scope)
    return cache_mod._code_identity(scope["f"].__code__)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("sum(x > 3 for x in v)", "sum(x > 4 for x in v)"),  # inside a generator expression
        ("sorted(v, key=lambda x: x[0])", "sorted(v, key=lambda x: x[1])"),
        ("min(v)", "max(v)"),  # the same bytecode, another name
    ],
)
def test_an_edit_inside_a_nested_function_is_seen(before: str, after: str) -> None:
    """A nested function's `repr` holds an address, so hashing a function's constants as one value
    dropped them all: 30 functions of the table and reading modules hid such an edit."""
    one, two = (_compiled(f"def f(v):\n    return {body}\n") for body in (before, after))
    assert one != two
    assert " at 0x" not in one


def test_a_docstring_changes_no_fingerprint() -> None:
    texts = [
        f'def f(v):\n    """{doc}"""\n    return [x for x in v]\n' for doc in ("One.", "Two.")
    ]
    assert _compiled(texts[0]) == _compiled(texts[1])


@pytest.mark.parametrize(
    "module", ["column_order", "pdf_fonts", "tables_marker", "table_rules", "tables", "reading"]
)
def test_a_change_to_any_module_a_pdfs_text_goes_through_moves_only_pdf(module, monkeypatch):
    import importlib

    before = _fingerprints()
    owner = importlib.import_module(f"doc_assistant.ingest.{module}")
    monkeypatch.setattr(owner, "A_NEW_LIMIT", 7, raising=False)
    cache_mod._table_fingerprint.cache_clear()
    after = _fingerprints()
    monkeypatch.undo()
    cache_mod._table_fingerprint.cache_clear()
    extraction_fingerprint.cache_clear()
    assert [s for s in before if after[s] != before[s]] == [".pdf"]
