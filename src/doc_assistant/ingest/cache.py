"""Extraction cache + content hashing — the bottom layer of the ingest package.

Turns a source file into its cached markdown (extracting + caching on a miss) and
hashes that content. The cached ``.md`` is the source-of-truth the rest of the
pipeline re-reads, so writes go through the atomic helper. Path/extractor config is
read dynamically (``config.X``) so a single seam is monkeypatch-able in tests.
"""

from __future__ import annotations

import dis
import hashlib
import importlib
import inspect
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from types import CodeType
from typing import Any

import structlog

from doc_assistant import config
from doc_assistant.ingest.extractors import (
    SUPPORTED_EXTENSIONS,
    IngestRefusedError,
    extract_to_markdown,
    ingest_refusal,
)
from doc_assistant.ingest.fsutil import atomic_write_text

log = structlog.get_logger(__name__)


#: Where caches for files outside the library folder live, under `config.CACHE_PATH`. A fixed
#: subdirectory so the referenced half of the cache is inspectable and deletable on its own.
_REFERENCED_CACHE_DIR = "referenced"

#: The extensions of every format but PDF. A PDF whose stem ends in one of them is named like them.
_OTHER_FORMATS = frozenset(SUPPORTED_EXTENSIONS - {".pdf"})


def _library_cache_name(original: Path) -> str:
    """The cache file's name for a file in the library folder (KI-116).

    A PDF keeps ``<stem>.md``, the name every cached PDF has had since 2026-06. Any other file is
    ``<name>.md``, extension included: ``paper.html`` -> ``paper.html.md``. Before 2026-12-20 it
    was ``paper.md`` too, so ``paper.html`` and ``paper.txt`` in one folder shared a cache entry
    and the last one read won. A PDF whose stem ends in another format's extension
    (``x.html.pdf``) takes its full name as well, or it would meet ``x.html``'s entry. The two
    shapes cannot meet: a plain PDF's stem never ends in another format's extension, and every
    full name does.
    """
    if (
        original.suffix.lower() == ".pdf"
        and Path(original.stem).suffix.lower() not in _OTHER_FORMATS
    ):
        return f"{original.stem}.md"
    return f"{original.name}.md"


def get_cache_path(original: Path) -> Path:
    """The cached ``.md`` for a source file, wherever that file lives (ADR-046, AD3b).

    A file **under the library folder** keeps the mirror layout: `data/sources/a/b.pdf` ->
    `data/cache/a/b.md`. A PDF's path is unchanged on purpose: every cached PDF depends on it, and
    moving it would re-extract every PDF. Every other format keeps its extension in the name
    (`a/b.html` -> `a/b.html.md`), so two files with one stem never share an entry (KI-116;
    `_library_cache_name`).

    A **referenced** file lives anywhere on disk, so there is no relative path to mirror. Its
    cache is keyed by a digest of its case-normalised absolute path, which gives the three
    properties the mirror layout gave for free: the same file always resolves to the same cache
    entry, two files with the same name in different folders never collide, and the name stays
    filesystem-legal whatever the source path contained. The digest is over the path rather than
    the bytes because this has to resolve *before* the file is read — and cheaply, since
    `registry.scan_root` calls it once per file on every listing.

    The stem is kept alongside the digest so the cache directory is still human-readable when
    someone goes looking for what a document extracted to.
    """
    try:
        relative = original.relative_to(config.DOCS_PATH)
    except ValueError:
        digest = hashlib.sha1(
            os.path.normcase(os.path.abspath(str(original))).encode("utf-8"),
            usedforsecurity=False,
        ).hexdigest()[:16]
        return config.CACHE_PATH / _REFERENCED_CACHE_DIR / digest / f"{original.stem}.md"
    return config.CACHE_PATH / relative.parent / _library_cache_name(original)


def cache_candidates(source_cache: str | None, source_original: str) -> Iterator[Path]:
    """The files of the open library that may hold a document's cached text, likeliest first; only
    those that exist, and never one outside ``config.CACHE_PATH`` (S-7).

    In order: the stored ``source_cache``; the same place in this library when the path is that of
    the folder it was copied or moved from; the path ``get_cache_path`` gives the source.
    """
    from doc_assistant.checks.stored_paths import is_confined, own_copies

    seen: set[Path] = set()

    def new(path: Path) -> bool:
        if path in seen or not path.is_file():
            return False
        seen.add(path)
        return is_confined(path, "cache")

    if source_cache:
        yield from filter(new, [Path(source_cache)])
        yield from filter(new, own_copies(source_cache, Path(config.CACHE_PATH)))
    if source_original:
        yield from filter(new, [get_cache_path(Path(source_original))])
        copies = own_copies(source_original, Path(config.DOCS_PATH))
        yield from filter(new, (get_cache_path(copy) for copy in copies))


def own_cache(source_cache: str | None, source_original: str) -> Path | None:
    """A document's cached ``.md`` in the open library, or None. What a delete may act on."""
    from doc_assistant.checks.stored_paths import confine

    found = next(cache_candidates(source_cache, source_original), None)
    if found is None:
        confine(source_cache, "cache")  # says so in the log when the file is another library's
    return found


def locate_cache(source_cache: str | None, source_original: str) -> Path | None:
    """Find a document's cached ``.md`` from its stored paths, or None. Never extracts, and never
    gives a file outside the open library.

    :func:`own_cache`, then a file of the cache's own name at the top of ``config.CACHE_PATH``, for
    paths stored on another computer. That last step matches a whole cache name, never a bare
    stem, which would find a namesake's text (KI-116).
    """
    found = own_cache(source_cache, source_original)
    if found is not None:
        return found
    flat: list[Path] = []
    if source_original:
        original = Path(source_original.replace("\\", "/"))
        flat.append(config.CACHE_PATH / _library_cache_name(original))
    if source_cache:
        flat.append(config.CACHE_PATH / Path(source_cache.replace("\\", "/")).name)
    return next((path for path in flat if path.is_file()), None)


def _fingerprint_path(cached: Path) -> Path:
    """Sibling of the cached ``.md`` holding the extractor identity that produced it.

    A separate file rather than a header inside the ``.md``: that file's bytes ARE the document
    text and are hashed into ``doc_hash``, so anything added to it would change every document's
    identity.
    """
    return cached.with_name(cached.name + ".fp")


# Manual escape hatch. Bump to force a re-extraction that the automatic parts below cannot see —
# e.g. a changed string literal that alters output without changing any bytecode. Rarely needed;
# it exists so "force everyone to re-extract" is always available in one line.
_EXTRACTION_VERSION = 2


def _referenced(code: CodeType) -> tuple[set[str], set[str]]:
    """(global names referenced, modules imported) by a code object and everything nested in it.

    Nested code objects matter: a comprehension or a closure compiles to its own object, so a call
    made only from inside one would otherwise be invisible to the walk.
    """
    names = set(code.co_names)
    imports = {
        i.argval
        for i in dis.get_instructions(code)
        if i.opname == "IMPORT_NAME" and isinstance(i.argval, str)
    }
    for const in code.co_consts:
        if isinstance(const, CodeType):
            sub_names, sub_imports = _referenced(const)
            names |= sub_names
            imports |= sub_imports
    return names, imports


def _class_parts(
    cls: type, ref: str, module_name: str, modules: set[str], constants: set[str]
) -> list[tuple[str, Any]]:
    """The functions a class defined in ``extractors`` runs, keyed ``Class.method`` (KI-91).

    Its own methods and those of any base written in the same module; a method a ``Protocol``
    base adds comes from ``typing`` and is skipped. A class-level value joins ``constants`` as
    ``Class.name``, like a module tunable. A base from elsewhere is a dependency like any imported
    class, so its package joins ``modules``; ``builtins`` is left out, its version is Python's.
    """
    found: list[tuple[str, Any]] = []
    for klass in cls.__mro__:
        if klass.__module__ != module_name:
            if klass.__module__ != "builtins":
                modules.add(klass.__module__.split(".")[0])
            continue
        owner = ref if klass is cls else klass.__qualname__
        for name, member in vars(klass).items():
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if isinstance(member, property):
                parts = [(f"{name}.get", member.fget), (f"{name}.set", member.fset)]
            elif inspect.isfunction(member):
                parts = [(name, member)]
            else:
                if not name.startswith("__"):
                    constants.add(f"{owner}.{name}")
                continue
            for key, fn in parts:
                if inspect.isfunction(fn) and fn.__module__ == module_name:
                    found.append((f"{owner}.{key}", fn))
    return found


def _module_attr(module: Any, dotted: str) -> Any:
    """``extractors.<name>`` or, for a class-level value, ``extractors.<Class>.<name>``."""
    obj = module
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _extraction_closure(
    blocked: frozenset[str], seeds: tuple[str, ...] = ()
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Walk out from ``extract_to_markdown`` **and** ``seeds``, never entering ``blocked``.

    Returns (``{attribute name: function}``, constant names, top-level module names).

    Walking from the dispatcher is what picks up whatever it does to *every* format — today
    ``strip_image_placeholders`` at the single exit — so a shared post-processing step added later
    cannot silently fall outside a format's identity. Blocking the *other* formats' entry points
    narrows the result back to this one.

    **``seeds`` is not an optimisation, it is a correctness requirement.** Every non-PDF format is
    dispatched through the ``_EXTRACTORS`` dict, which is a runtime lookup: a static walk cannot
    follow it, so `extract_epub` is unreachable from `extract_to_markdown` and an EPUB fix would
    not invalidate a single EPUB cache — KI-40 reintroduced, silently. Seeding the walk with the
    format's own entry function is what closes that hole. Measured, not assumed: before this, the
    `.epub` closure held two functions and neither was `extract_epub`.

    **Keyed and returned by the name the function is bound to on the module, and the *object* is
    carried out rather than the name alone.** Both halves matter, and for the same reason: the
    caller used to hash ``getattr(extractors, name).__code__``, re-resolving a name this walk had
    already resolved. A function whose ``__name__`` differs from its attribute — an alias, or any
    decorator that does not carry ``functools.wraps`` — made that lookup raise, and the caller's
    blanket ``except`` turned it into the whole-module fingerprint: a silent, corpus-wide
    re-extraction (61 min for 97 documents; ~55 h projected at 10,000) triggered by a rename.
    """
    from doc_assistant.ingest import extractors

    functions: dict[str, Any] = {}
    constants: set[str] = set()
    modules: set[str] = set()
    classes: set[str] = set()
    stack: list[tuple[str, Any]] = [("extract_to_markdown", extractors.extract_to_markdown)]
    for seed in seeds:
        obj = getattr(extractors, seed, None)
        if inspect.isfunction(obj):
            stack.append((seed, obj))

    while stack:
        attr, fn = stack.pop()
        if attr in functions:
            continue
        functions[attr] = fn
        names, imports = _referenced(fn.__code__)
        modules |= {m.split(".")[0] for m in imports}
        for ref in names:
            obj = getattr(extractors, ref, None)
            if obj is None:
                continue  # an attribute name, a builtin, or a local — not this module's global
            if inspect.isfunction(obj) and obj.__module__ == extractors.__name__:
                if ref not in blocked:
                    stack.append((ref, obj))
            elif inspect.ismodule(obj):
                modules.add(obj.__name__.split(".")[0])
            elif inspect.isclass(obj) and obj.__module__ == extractors.__name__:
                # A class written here is code, not a dependency (KI-91): hashing its package's
                # version put the app's own version into the PDF fingerprint, so every release
                # re-read every PDF, while an edit to its methods between releases went unseen.
                if ref not in classes:
                    classes.add(ref)
                    stack.extend(_class_parts(obj, ref, extractors.__name__, modules, constants))
            elif inspect.isclass(obj) or inspect.isbuiltin(obj):
                # An imported symbol (`BeautifulSoup`): its package version is what matters,
                # because the behaviour lives there rather than here.
                origin = getattr(obj, "__module__", None)
                if origin:
                    modules.add(origin.split(".")[0])
            else:
                constants.add(ref)  # a module-level tunable; its VALUE changes output

    return functions, sorted(constants), sorted(modules)


#: What the fingerprint calls ``extractors``, wherever the module lives. Two of its hashed values
#: carry its import path (``__name__`` and its logger), so without this a move of the file would
#: read every PDF in every library again (ADR-067, choice 5). Never change it.
_EXTRACTORS_IDENTITY = "doc_assistant.extractors"


def _code_identity(code: CodeType) -> str:
    """What a function does, as text that is the same in every process: its bytecode, the names it
    uses, its constants, and the same of every code object nested in it.

    A lambda, a generator expression or an inner function is a constant of the function that holds
    it, and its `repr()` carries a memory address. Hashing the constants as one value therefore
    dropped them all, and an edit inside such a function was not seen (30 functions of the table
    and reading modules, 2026-12-27). A docstring is left out: it cannot change what is read."""
    parts = [code.co_code.hex(), repr(code.co_names)]
    documented = not code.co_name.startswith("<")  # a lambda has no docstring to leave out
    for i, const in enumerate(code.co_consts):
        if isinstance(const, CodeType):
            parts.append(_code_identity(const))
        elif not (i == 0 and documented and isinstance(const, str)):
            parts.append(_stable_repr(const))
    return "|".join(parts)


def _stable_repr(obj: object) -> str:
    """A representation that is identical across processes. Addresses are the trap.

    `repr()` of anything holding function or object references embeds a memory address
    (`<function extract_epub at 0x...>`), which changes every run — so hashing it would make the
    fingerprint non-deterministic and no cache entry would ever read fresh again. Measured, not
    theorised: `_EXTRACTORS` is exactly such a value.

    A compiled regex reprs its pattern, which is the part that changes behaviour. A mapping is
    reduced to its sorted keys because that is its structural contribution — any *function* it
    holds is already hashed on its own by the closure walk.

    **A set is the second trap (KI-112).** A set of strings iterates in a different order in
    every process (hash randomisation), so its `repr()` did too: `_DOCX_SKIP`, `_ODT_SKIP` and
    `_NOTE_ROLES` gave five formats a new fingerprint at every launch. A set is written with its
    elements sorted, also inside a tuple or a list. A value that holds no set keeps the text it
    always had, so no fingerprint stored before this moves but those five.
    """
    if isinstance(obj, re.Pattern):
        return f"re({obj.pattern!r},{obj.flags})"
    if isinstance(obj, Mapping):
        return f"keys({sorted(map(str, obj))})"
    text = repr(obj)
    if " at 0x" in text or " object at " in text:
        return f"<unstable {type(obj).__name__}>"
    if _holds_a_set(obj):
        return _ordered_repr(obj)
    return text


def _holds_a_set(obj: object) -> bool:
    """Whether a set sits in ``obj`` or in a tuple or list inside it."""
    if isinstance(obj, set | frozenset):
        return True
    if isinstance(obj, tuple | list):
        return any(_holds_a_set(item) for item in obj)
    return False


def _ordered_repr(obj: object) -> str:
    """``repr(obj)`` with every set's elements sorted by their own text.

    A tuple or a list is written as `repr()` writes it, so only the sets differ from the plain
    text. Sorted by text rather than by value: a set may mix types that do not compare.
    """
    if isinstance(obj, set | frozenset):
        return f"{type(obj).__name__}([{', '.join(sorted(_ordered_repr(item) for item in obj))}])"
    if isinstance(obj, tuple):
        inner = ", ".join(_ordered_repr(item) for item in obj)
        return f"({inner},)" if len(obj) == 1 else f"({inner})"
    if isinstance(obj, list):
        return f"[{', '.join(_ordered_repr(item) for item in obj)}]"
    return repr(obj)


def _module_version(name: str) -> str:
    """A dependency's version for fingerprinting. Absent and unversioned are distinct answers."""
    try:
        mod = importlib.import_module(name)
    except Exception:
        return "absent"
    version = getattr(mod, "__version__", None) or getattr(mod, "VersionBind", None)
    return str(version) if version else "unversioned"


def _whole_module_fingerprint() -> str:
    """The pre-KI-48 scope: every function in ``extractors``.

    The safe answer whenever per-format scoping cannot be trusted.
    """
    from doc_assistant.ingest import extractors

    h = hashlib.sha256()
    h.update(str(_EXTRACTION_VERSION).encode())
    h.update(str(config.PDF_EXTRACTOR).encode())
    h.update(repr(extractors._TEXT_LAYER_KEPT_MIN).encode())
    for name, fn in sorted(inspect.getmembers(extractors, inspect.isfunction)):
        if getattr(fn, "__module__", None) != extractors.__name__:
            continue
        h.update(name.encode())
        h.update(fn.__code__.co_code)
    for module_name in ("pymupdf", "pymupdf4llm"):
        h.update(f"{module_name}={_module_version(module_name)}".encode())
    return h.hexdigest()[:16]


@cache
def extraction_fingerprint(suffix: str | None = None) -> str:
    """Identity of the extraction pipeline **for one format**: bump-free invalidation (KI-40).

    The cached ``.md`` is derived from **(source bytes, extractor code, extractor config,
    extraction dependencies)**, but freshness used to track only the first — so every extraction
    improvement this project shipped was invisible to anyone who had already ingested. KI-14
    (image placeholders), KI-29 (page markers in the embeddings) and the 2026-08-07 text-layer
    fallback all had that hole: the corpus that most needs a fix was the one guaranteed not to
    get it.

    **Scoped per format since KI-48.** Hashing every function in ``extractors`` meant an
    EPUB/HTML-only change invalidated all 97 PDF caches — a whole-corpus re-extraction for a fix
    that provably could not alter a single PDF — because bytecode hashing cannot tell which format
    a change touched. The scope is now the transitive closure of what *this* format's extraction
    actually executes, derived by walking the call graph rather than from a list somebody has to
    remember to update. ``suffix=None`` keeps the whole-module scope.

    What goes in, and why each:

    * **the reachable functions' bytecode** — a logic change must invalidate the cache *without
      anyone remembering to bump a constant*. Bytecode, not source, so it works in the frozen
      build (PyInstaller ships ``.pyc``, and ``inspect.getsource`` would raise), and so comments
      and docstrings — which cannot change output — do not force a re-extraction. A class
      written in ``extractors`` that they name counts as code too: its methods are hashed the
      same way, never its package's version, which is the app's own (KI-91);
    * **the module-level constants those functions reference** — a global is referenced by *name*
      from a function, so its value never appears in ``co_code``. ``_TEXT_LAYER_KEPT_MIN`` is
      exactly such a knob, and changing it changes output. Collected by the walk, so a new one
      cannot be forgotten the way the old hand-listed single entry could;
    * **the dependency versions reached from those functions** — a PyMuPDF upgrade changes
      extraction output without a line of our code changing, and that is a real cause, not a
      hypothetical;
    * **``config.PDF_EXTRACTOR``**, for PDFs only — it selects which extractor runs at all.

    **Failure is safe by construction.** Any error in the walk falls back to the whole-module
    fingerprint: over-invalidating costs CPU, while under-invalidating silently serves text no
    current version would produce, which is the KI-40 failure this exists to prevent.

    Cached per suffix: it is asked once per document and cannot change mid-run.
    """
    from doc_assistant.ingest import extractors

    try:
        # By the name each function is **bound to on the module**, never by its ``__name__``.
        # `blocked` is tested against the attribute names the walk reads out of ``co_names``, so a
        # function whose ``__name__`` differs from its attribute — an alias, or a decorator without
        # `functools.wraps` — would put a string in `blocked` that the walk can never match, and
        # the other formats' entry points would quietly stay inside this format's scope.
        attr_of = {
            id(obj): attr
            for attr, obj in vars(extractors).items()
            if inspect.isfunction(obj) and obj.__module__ == extractors.__name__
        }
        entries = {attr_of.get(id(fn), fn.__name__) for fn in extractors._EXTRACTORS.values()}
        pdf_entry = attr_of.get(
            id(extractors.extract_pdf_pymupdf), extractors.extract_pdf_pymupdf.__name__
        )
        entries.add(pdf_entry)
        if suffix is None:
            required: str | None = None
            blocked: frozenset[str] = frozenset()  # every entry stays reachable
        else:
            entry = extractors._EXTRACTORS.get(suffix)
            required = (
                attr_of.get(id(entry), getattr(entry, "__name__", "")) if entry else pdf_entry
            )
            blocked = frozenset(entries - {required})
        seeds = () if required is None else (required,)
        functions, constants, modules = _extraction_closure(blocked, seeds)
        # There is deliberately no "is `required` reachable?" assertion here. It read as the
        # KI-40 guard and could not fail: `required` is passed in as a *seed*, and every seed is
        # recorded unconditionally — which is the entire reason seeds exist, since the
        # `_EXTRACTORS` dispatch is a runtime lookup no static walk can follow. The invariant it
        # appeared to protect (a format's own extractor is hashed into that format's
        # fingerprint) is real, and is checked behaviourally by
        # `test_a_change_to_a_formats_entry_point_moves_only_that_format` — where it can fail.
    except Exception as e:
        log.warning("extraction_fingerprint_fallback", suffix=suffix, error=str(e))
        return _whole_module_fingerprint()

    h = hashlib.sha256()
    h.update(str(_EXTRACTION_VERSION).encode())
    h.update(b"scope:" + (suffix or "*").encode())
    if suffix is None or suffix == ".pdf":
        h.update(str(config.PDF_EXTRACTOR).encode())
    # The walk already resolved these; hashing the object it handed back rather than re-resolving
    # the name is what keeps a rename from silently costing a whole-corpus re-extraction.
    for name in sorted(functions):
        h.update(name.encode())
        h.update(functions[name].__code__.co_code)
    for name in constants:
        # The module's own path is written as it was when these were first stored (ADR-067).
        value = _stable_repr(_module_attr(extractors, name))
        h.update(f"{name}={value.replace(extractors.__name__, _EXTRACTORS_IDENTITY)}".encode())
    for name in modules:
        h.update(f"{name}={_module_version(name)}".encode())
    if suffix is None or suffix == ".pdf":
        # The reading and the table splice run inside `load_or_extract`, outside `extractors`'
        # call graph, yet their output is part of the cached text (0.9.0: ADR-068,
        # `docs/specs/ingestion-record.md` rule 4).
        h.update(b"tables:" + _table_fingerprint().encode())
    return h.hexdigest()[:16]


@cache
def _table_fingerprint() -> str:
    """Identity of what a PDF's text goes through outside `extractors`: the order of a page's boxes
    (`column_order`), its fonts (`pdf_fonts`, KI-118), then the reading (`reading`, ADR-068) and
    the table splice (`tables`, its finder `table_rules`, ADR-071, its place in the page
    `tables_marker`, and `regions`), whole-module, plus PyMuPDF, which the finder reads the page
    with.

    Whole-module rather than a call-graph walk because these modules serve those two passes and
    nothing else, so over-invalidating here costs nothing a narrower scope would save. Functions
    by what they do (:func:`_code_identity`), module-level constants by value (``MIN_ROWS``
    changes output), the dependency by its version.
    """
    from doc_assistant.ingest import (
        column_order,
        pdf_fonts,
        reading,
        regions,
        table_rules,
        tables,
        tables_marker,
    )

    h = hashlib.sha256()
    modules = (tables, table_rules, regions, reading, column_order, pdf_fonts, tables_marker)
    for module in modules:
        for name, obj in sorted(vars(module).items()):
            if inspect.isfunction(obj) and obj.__module__ == module.__name__:
                h.update(f"{module.__name__}.{name}".encode())
                h.update(_code_identity(obj.__code__).encode())
            elif name.isupper() and isinstance(obj, int | float | str | tuple | frozenset):
                h.update(f"{module.__name__}.{name}={_stable_repr(obj)}".encode())
    h.update(f"pymupdf={_module_version('pymupdf')}".encode())
    return h.hexdigest()[:16]


def is_cache_fresh(original: Path, cached: Path) -> bool:
    """Whether ``cached`` still reflects both the source bytes **and** the current extractor.

    The extractor half is KI-40: an mtime-only check let an improved extractor sit unused behind
    caches written by the old one. A cache with no recorded fingerprint (written before this
    existed) is **stale** — which is the point: those are precisely the caches holding output no
    current version would produce.
    """
    return (
        cached.exists()
        and not source_differs(original, cached)
        and _written_by_this_version(original, cached)
    )


def _written_by_this_version(original: Path, cached: Path) -> bool:
    try:
        recorded = _fingerprint_path(cached).read_text(encoding="utf-8").strip()
    except OSError:
        return False  # never fingerprinted, or unreadable → re-extract
    return recorded == document_fingerprint(original)


@dataclass(frozen=True)
class SourceRecord:
    """The file a cached text was read from, as it was then. ``sha256`` is ``None`` for a text
    cached before this was kept: its file was not hashed when it was read."""

    size: int
    mtime_ns: int
    sha256: str | None

    @classmethod
    def of(cls, source: Path, *, hashed: bool = True) -> SourceRecord:
        """The record of ``source`` as it is now. ``hashed=False`` does not open the file."""
        from doc_assistant.ingest.sources_manifest import sha256_file

        stat = source.stat()
        return cls(stat.st_size, stat.st_mtime_ns, sha256_file(source) if hashed else None)


#: The coarsest step a file's date is stored in (FAT and exFAT, two seconds): a copy through such
#: a disk comes back with a date this far off. A fact about disks, not a setting.
_DATE_STEP_NS = 2_000_000_000


def source_record_path(cached: Path) -> Path:
    """Sibling of the cached ``.md`` holding the size, date and SHA-256 of the file it was read
    from (``{"version": 1, "size", "mtime_ns", "sha256"}``). A separate file for the same reason as
    the fingerprint: the ``.md``'s bytes are the document's identity."""
    return cached.with_name(cached.name + ".source.json")


def read_source_record(cached: Path) -> SourceRecord | None:
    """What was recorded of this cache's file, or None (a cache from before it was kept)."""
    try:
        data = json.loads(source_record_path(cached).read_text(encoding="utf-8"))
        return SourceRecord(
            int(data["size"]), int(data["mtime_ns"]), data["sha256"] and str(data["sha256"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_source_record(cached: Path, record: SourceRecord) -> None:
    atomic_write_text(source_record_path(cached), json.dumps({"version": 1, **asdict(record)}))


def source_differs(original: Path, cached: Path) -> bool:
    """Whether the file looks like another one than the text was read from. Asks for its size and
    date only, so a scan of a large library stays quick.

    A date newer than the cache was the whole test until 2026-12-24, so a file replaced by one
    with an **older** date (a corrected copy out of a mail or an archive) was never read again.
    That rule still decides where nothing was recorded."""
    now = original.stat()
    newer = cached.stat().st_mtime < now.st_mtime
    then = read_source_record(cached)
    if then is None:
        return newer
    if now.st_size != then.size:
        return True
    if now.st_mtime_ns == then.mtime_ns:
        return False
    return newer or abs(now.st_mtime_ns - then.mtime_ns) > _DATE_STEP_NS


#: The parsed ignore list, by (path, mtime_ns, size) of the file it was read from: a registry scan
#: asks once per document, and reparsing the same file thousands of times buys nothing.
_ignore_list_memo: dict[tuple[str, int, int], list[dict[str, Any]]] = {}


def ignore_entry_is_valid(entry: object) -> bool:
    """Whether an ignore-list entry has the shape every reader of the list relies on."""
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("size", 0), int)
        and isinstance(entry.get("keep", []), list)
        and isinstance(entry.get("spacing", {}), dict)
    )


def _ignore_list() -> list[dict[str, Any]]:
    """The entries of ``config.REJOIN_IGNORE_PATH`` (ADR-056), or none.

    The file is ``{"version": 1, "documents": [{"sha256", "size", "file", "keep": [...]}]}``.
    An unreadable or malformed file is logged and read as empty rather than failing an ingest
    (inform, don't block) — which means its entries stop applying, so the warning says so. An
    entry of the wrong shape is skipped the same way, and the others still apply.
    """
    path = Path(config.REJOIN_IGNORE_PATH)
    try:
        st = path.stat()
    except OSError:
        return []
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _ignore_list_memo:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            documents = list(data.get("documents", []))
        except (OSError, ValueError, AttributeError, TypeError) as e:
            log.warning(
                "rejoin_ignore_unreadable",
                path=str(path),
                error=str(e),
                hint="its entries do not apply until it is fixed; spacing closes everywhere",
            )
            documents = []
        entries = [e for e in documents if ignore_entry_is_valid(e)]
        if len(entries) < len(documents):
            log.warning(
                "rejoin_ignore_entries_skipped",
                path=str(path),
                skipped=len(documents) - len(entries),
                hint="those entries do not apply until they are fixed",
            )
        _ignore_list_memo.clear()
        _ignore_list_memo[key] = entries
    return _ignore_list_memo[key]


def rejoin_overrides(original: Path) -> tuple[frozenset[str], dict[str, str]]:
    """The ignore list's entries for ``original`` (ADR-056): the runs kept as extracted (``"*"``
    keeps them all), and the runs spaced the user's way, as ``{spaced form: chosen form}``.

    Keyed by the PDF's sha256, so an entry follows the file through a move or a rename. The size
    recorded beside each hash is checked first, so a PDF is hashed only when an entry could be
    its own: an empty or absent list costs one ``stat`` and nothing else."""
    if original.suffix.lower() != ".pdf":
        return frozenset(), {}
    entries = _ignore_list()
    if not entries:
        return frozenset(), {}
    try:
        size = original.stat().st_size
    except OSError:
        return frozenset(), {}
    candidates = [e for e in entries if e.get("size") == size]
    if not candidates:
        return frozenset(), {}
    from doc_assistant.ingest.sources_manifest import sha256_file

    digest = sha256_file(original)
    keep: set[str] = set()
    spacing: dict[str, str] = {}
    for e in candidates:
        if e.get("sha256") == digest:
            keep.update(str(k) for k in e.get("keep", []))
            spacing.update({str(k): str(v) for k, v in e.get("spacing", {}).items()})
    return frozenset(keep), spacing


def rejoin_ignore_entries(original: Path) -> frozenset[str]:
    """The spaced forms the ignore list keeps for ``original`` (ADR-056); ``"*"`` keeps all."""
    return rejoin_overrides(original)[0]


def document_fingerprint(original: Path) -> str:
    """The fingerprint one document's cache must carry: its format's, plus its ignore-list entries.

    A document with no entries carries exactly ``extraction_fingerprint(suffix)``, so the list
    changes nothing for anyone who has not written one. A document with entries carries a digest
    of them too, so adding, changing or removing an entry re-extracts that document alone."""
    base = extraction_fingerprint(original.suffix.lower())
    keep, spacing = rejoin_overrides(original)
    if not keep and not spacing:
        return base
    lines = sorted(keep) + [f"{k}\t{v}" for k, v in sorted(spacing.items())]
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:8]
    return f"{base}+keep:{digest}"


#: The table record's versions this code reads: 1 before ADR-071, 2 since.
TABLES_RECORD_VERSIONS = (1, 2)


def tables_record_path(cached: Path) -> Path:
    """Sibling of the cached ``.md`` holding what the table splice found when it was written.

    JSON ``{"version": 2, "extracted", "pages_read", "uncertain", "captions_without_table",
    "seconds", "error"}`` (version 1, before ADR-071, had ``candidate_pages`` and no ``uncertain``
    or ``captions_without_table``; both are read). Written with the
    text, so the extraction record (`ingest.record`) can say what the splice did after a run in
    which the text came from a parallel worker. A file apart from the ``.md`` for the reason the
    fingerprint is: the ``.md``'s bytes are the document's identity."""
    return cached.with_name(cached.name + ".tables.json")


def read_tables_record(cached: Path) -> dict[str, Any] | None:
    """The splice's facts for this cache, or None when none were written (a cache from before
    0.9.0, or a format with no tables)."""
    try:
        data = json.loads(tables_record_path(cached).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (
        data if isinstance(data, dict) and data.get("version") in TABLES_RECORD_VERSIONS else None
    )


def reading_record_path(cached: Path) -> Path:
    """Sibling of the cached ``.md`` holding what the reading changed (ADR-068): the hyphens kept,
    the pages read again, and every figure text and running line left out of the passages, each
    with its page. Written with the text, like the table record."""
    return cached.with_name(cached.name + ".reading.json")


def read_reading_record(cached: Path) -> dict[str, Any] | None:
    """The reading's record for this cache, or None when none was written (not a PDF, or a cache
    from before 0.9.0)."""
    from doc_assistant.ingest.reading import READING_VERSION

    try:
        data = json.loads(reading_record_path(cached).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("version") == READING_VERSION else None


def _read_as_the_page_shows(original: Path, cached: Path, text: str) -> str:
    """ADR-068's reading of a PDF's freshly extracted text, with its record written beside the
    cache. Never fails an extraction (`reading.read_as_the_page_shows` returns the text unchanged
    on an error, and records it)."""
    from doc_assistant.ingest.reading import read_as_the_page_shows

    text, record = read_as_the_page_shows(original, text)
    atomic_write_text(reading_record_path(cached), json.dumps(record))
    return text


def _splice_tables(original: Path, cached: Path, text: str) -> str:
    """Splice the PDF's tables into its freshly extracted text, and record what was found.

    The splice `scripts/extract_tables.py` performs, moved to the moment of extraction so the
    chunks are cut from the spliced text (spec rule 3). Each table goes on its own page (ADR-071);
    tables the finder is unsure of, and captions owning no table, are recorded, not spliced.
    **It never fails an extraction:** an error is recorded and the text kept as extracted.
    """
    import time

    from doc_assistant.ingest.tables import find_tables, splice_tables

    started = time.perf_counter()
    facts: dict[str, Any] = {
        "version": 2,
        "extracted": 0,
        "pages_read": [],
        "uncertain": [],
        "captions_without_table": [],
        "error": None,
    }
    try:
        found = find_tables(str(original))
        facts["extracted"] = len(found.tables)
        facts["pages_read"] = found.pages_read
        facts["uncertain"] = found.uncertain
        facts["captions_without_table"] = found.captions_without_table
        if found.tables:
            text = splice_tables(text, found.tables)
    except Exception as e:  # a table pass must not lose the document's text
        log.warning("table_splice_failed", file=original.name, error=str(e))
        facts["error"] = f"{type(e).__name__}: {e}"
    facts["seconds"] = round(time.perf_counter() - started, 3)
    atomic_write_text(tables_record_path(cached), json.dumps(facts))
    return text


def spacing_record_path(cached: Path) -> Path:
    """Sibling of the cached ``.md`` holding the letter-spacing runs its extraction found (ADR-056
    point 7). A separate file for the same reason as the fingerprint: the ``.md``'s bytes are the
    document's identity."""
    return cached.with_name(cached.name + ".spacing.json")


def read_spacing_record(cached: Path) -> list[dict[str, Any]]:
    """The runs recorded beside ``cached``, or none (no record: nothing was found, or the cache
    predates the record). An unreadable record is logged and read as empty."""
    path = spacing_record_path(cached)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        log.warning("spacing_record_unreadable", path=str(path), error=str(e))
        return []
    runs = data.get("runs", []) if isinstance(data, dict) else []
    return [r for r in runs if isinstance(r, dict)]


_PAGE_MARKER = re.compile(r"<!--\s*page:(\d+)\s*-->")


def locate_spacing_runs(text: str, runs: list[dict[str, Any]]) -> None:
    """Give each recorded run its character span in ``text``, in place (ADR-056 point 8).

    ``start`` and ``end`` are where the run's ``written`` form sits in the cached markdown, so a
    reader can check ``text[start:end] == written`` before acting on a run; both are None for a
    run that is not there (``in_text`` False, or its page holds no such text). A run is looked for
    in its own page's part of the text, and an occurrence another run of that page already claimed
    is passed over, so a running head on every page, or a closed word the body also uses, keeps
    one span per run.

    Here, not in ``extractors``: a span describes the text written, not how it was extracted, so
    changing how spans are found must not re-extract anything (KI-48). A later pass that rewrites
    the cache (the table splices) can move them; the reader's check is what catches that."""
    marks = list(_PAGE_MARKER.finditer(text))
    pages: dict[int, tuple[int, int]] = {}
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        pages.setdefault(int(mark.group(1)), (mark.end(), end))
    claimed: set[int] = set()
    for run in runs:
        run["start"] = run["end"] = None
        written = run.get("written")
        section = pages.get(run.get("page", -1))
        if section is None or not run.get("in_text") or not written:
            continue
        lo, hi = section
        at = text.find(written, lo, hi)
        while at >= 0 and at in claimed:
            at = text.find(written, at + 1, hi)
        if at >= 0:
            claimed.add(at)
            run["start"], run["end"] = at, at + len(written)


def _stale_reason(original: Path, cached: Path) -> str:
    """Why a cache entry is being re-extracted — for the log line, not for control flow.

    Worth distinguishing: "the file changed" is expected and self-explanatory, while "the extractor
    changed" means a one-off re-extraction of the whole library and would otherwise look like an
    unexplained slowdown.
    """
    if not cached.exists():
        return "no_cache"
    if source_differs(original, cached):
        return "source_changed"
    return "extractor_changed"


def write_cache(
    cached: Path,
    text: str,
    *,
    source: Path,
    spacing_record: list[dict[str, Any]] | None = None,
    source_record: SourceRecord | None = None,
) -> None:
    """Write a cache entry: the markdown **and** the fingerprint of the extractor that made it.

    ``source`` is the file the text was extracted *from*, and it is required rather than optional
    because the fingerprint is scoped per format since KI-48: a caller that guessed wrong — or
    omitted it and got the whole-module scope — would write an entry that `is_cache_fresh` can
    never match, re-extracting that document on every single run. Passing the source makes the
    two sides derive the scope from the same fact.

    A cache entry is that *pair* — a ``.md`` without its ``.fp`` reads as stale (KI-40). This is
    the single place that fact lives, so callers cannot half-write one. Tests that fabricate a
    "already ingested" state use it for the same reason: five separate hand-rolled cache writes are
    exactly how the definition drifted the first time.

    Atomic, because this cached ``.md`` is the source-of-truth the next ingest re-hashes and a
    crash mid-write must not leave a truncated cache that ``is_cache_fresh`` trusts (the same
    hazard the table-splice writers share — see ``fsutil.atomic_write_text``).

    Fingerprint **last**: if that write fails, the entry reads as stale and is re-extracted next
    run — wasteful but correct. The reverse order could vouch for a truncated ``.md``.

    ``spacing_record`` is the letter-spacing runs this text's extraction found (ADR-056 point 7),
    each given its span in ``text`` (:func:`locate_spacing_runs`) and written between the two, so
    a fingerprint never vouches for a record of other text. An empty list removes a previous
    record; ``None`` leaves it alone, for a caller that rewrites the text without extracting it
    again.

    ``source_record`` is the file as it was *before* it was read, so that one changed while it was
    being read is read again. ``None`` records it as it is now.
    """
    atomic_write_text(cached, text)
    _write_source_record(cached, source_record or SourceRecord.of(source))
    if spacing_record is not None:
        record = spacing_record_path(cached)
        if spacing_record:
            locate_spacing_runs(text, spacing_record)
            atomic_write_text(record, json.dumps({"version": 1, "runs": spacing_record}))
        else:
            record.unlink(missing_ok=True)
    atomic_write_text(_fingerprint_path(cached), document_fingerprint(source))


def load_or_extract(original: Path) -> str:
    """The cached markdown for ``original``, extracting it first when the cache is stale.

    Raises ``IngestRefusedError`` before opening a file that is over the size caps or an archive
    shaped like a zip bomb (docs/security.md S-1). A fresh cache is served without the check: the
    file is not opened. The check sits here rather than in ``extract_to_markdown`` because that
    function's call graph is the extraction fingerprint — a change there re-extracts every
    document (KI-48).
    """
    cached = get_cache_path(original)
    if is_cache_fresh(original, cached):
        if read_source_record(cached) is None:
            _write_source_record(cached, SourceRecord.of(original, hashed=False))
        return cached.read_text(encoding="utf-8")
    if _only_its_date_changed(original, cached):
        return cached.read_text(encoding="utf-8")
    return extract_into(original, cached, reason=_stale_reason(original, cached))


def _only_its_date_changed(original: Path, cached: Path) -> bool:
    """Whether a file that looks different holds the same bytes, which are then not extracted
    again: a library copied to another disk has new dates on every file. Records the new date."""
    then = read_source_record(cached)
    if then is None or then.sha256 is None or not cached.exists():
        return False
    if original.stat().st_size != then.size or not _written_by_this_version(original, cached):
        return False
    now = SourceRecord.of(original)
    if now.sha256 != then.sha256:
        return False
    _write_source_record(cached, now)
    return True


def extract_into(original: Path, cached: Path, *, reason: str) -> str:
    """Extract ``original`` and write its cache entry at ``cached``, whatever is there now.

    ``cached`` is the file's own entry on the ordinary path, and a file set aside for a re-run
    (`ingest.reread`), which must not touch the entry in use until its passages are stored.
    Raises ``IngestRefusedError`` as :func:`load_or_extract` does.
    """
    refusal = ingest_refusal(original)
    if refusal is not None:
        raise IngestRefusedError(refusal)
    log.info("extracting", file=original.name, reason=reason)
    source_record = SourceRecord.of(original)
    keep, spacing = rejoin_overrides(original)
    record: list[dict[str, Any]] = []
    text = extract_to_markdown(
        original,
        pdf_extractor=config.PDF_EXTRACTOR,
        keep_spaced=keep,
        spacing=spacing,
        record=record,
    )
    if original.suffix.lower() == ".pdf":
        text = _read_as_the_page_shows(original, cached, text)
        text = _splice_tables(original, cached, text)
    # One kind of line end, so what is hashed now is what the next run reads back: the cache is a
    # text file, and a lone carriage return in it (an HTML page's ``&#13;``) comes back as a new
    # line, which gave the document a second hash and indexed it again.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    write_cache(cached, text, source=original, spacing_record=record, source_record=source_record)
    return text


def entry_paths(cached: Path) -> list[Path]:
    """Every file of one cache entry: the records of the text, the ``.md``, the record of the file
    it was read from, and the fingerprint.

    In the order they must be written: the fingerprint last, because it is what vouches for the
    others (:func:`write_cache`). A new kind of record belongs in this list."""
    return [
        spacing_record_path(cached),
        tables_record_path(cached),
        reading_record_path(cached),
        cached,
        source_record_path(cached),
        _fingerprint_path(cached),
    ]


def document_hash(text: str, source: Path) -> str:
    """What a document is recorded under: :func:`doc_hash` of its text.

    A file that gave no words (a scan nothing has read) gives page marks and nothing else, the same
    for every such file of its length. There the file's own bytes count too: under the marks alone,
    two scans were one document, and their images shared a folder (KI-79).
    """
    from .chunking import clean_chunk_text  # deferred: chunking is not needed to read a cache

    if clean_chunk_text(text).strip():
        return doc_hash(text)
    return doc_hash(text + hashlib.sha256(source.read_bytes()).hexdigest())


def doc_hash(text: str) -> str:
    """Content-only hash. Path-independent so documents survive moves/renames."""
    h = hashlib.sha256()
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:16]
