"""Guard tests for definition candidates (ADR-053, ROADMAP 93 slice a).

The contract the user set: definitions from the text, from a model and from the user live side by
side, **none overwrites another**, and the user chooses case by case. Every test here pins one half
of that — the extraction finds and grades, the store never replaces, choosing is undoable, and a
merge or the boot migration cannot lose a definition. No model, no network, no vector store: the
extraction takes its chunks as an argument.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from doc_assistant.db.models import (
    Base,
    Concept,
    ConceptDefinition,
    ConceptDefinitionEvent,
    Document,
)
from doc_assistant.knowledge.definitions import (
    DefinitionError,
    PassageHit,
    add_user_definition,
    choose_definition,
    dismiss_definition,
    extract_definitions,
    find_passages,
    find_usages,
    load_definitions,
    passage_evidence,
    restore_definition,
    sentence_spans,
    undo_last,
    write_passages,
)


@pytest.fixture
def temp_db(monkeypatch):
    """A fresh temp SQLite with the current schema, engine + session factory patched."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    engine = create_engine(f"sqlite:///{path}", future=True)

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    from doc_assistant.db import session as session_module

    monkeypatch.setattr(session_module, "_engine", engine)
    monkeypatch.setattr(
        session_module,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()
    with contextlib.suppress(OSError):
        os.unlink(path)


# Built with chr() so the file stays plain ASCII-escaped: a newline, and two title-block marks.
NL = chr(10)
AST, DAGGER = chr(0x2217), chr(0x2020)

# A two-document mini-library: a survey that introduces the term, and a paper that uses it.
SURVEY = (
    "## 3.5.1 Knowledge Distillation"
    + NL
    + "Knowledge distillation refers to a general set of techniques "
    "where a smaller student model learns to mimic a larger teacher model [Hinton et al., 2015]. "
    "It is widely used. Knowledge distillation is often combined with pruning."
)
PAPER = (
    "We compress the ranker with knowledge distillation, following Hinton et al. (2015) closely. "
    "Our results hold across both datasets. "
    "In our set-up, knowledge distillation is a way to shrink the ranker."
)
CHUNKS = [
    ("survey:p0", "survey", SURVEY),
    ("paper:p0", "paper", PAPER),
]


def _texts(hits: list[PassageHit]) -> list[str]:
    return [h.text for h in hits]


# ============================================================
# Finding and grading — pure
# ============================================================


def test_every_candidate_is_a_verbatim_substring_of_its_chunk():
    """ADR-043: a quoted sentence is quoted, not rewritten — even the heading cut keeps it a
    substring of what the document says."""
    hits = find_passages([("kd", "knowledge distillation")], CHUNKS)["kd"]
    by_key = dict((k, t) for k, _, t in CHUNKS)
    assert hits
    for h in hits:
        assert h.text in by_key[h.chunk_key]


def test_a_definition_in_an_appendix_after_the_reference_list_is_found():
    """KI-59: only the list is cut. A chunk that holds the list and text on both sides of it is
    read in two pieces, each a substring of it."""
    from doc_assistant.knowledge.definitions import body_pieces

    body = "We measured recall on every query in the set. " * 20
    entries = "".join(
        f"- Smith, J. ({y}). A drift metric is a title. Neuron 1.\n\n" for y in (2017, 2018, 2019)
    )
    appendix = "## A Metrics\n\nA drift metric is a measure of change over time.\n"
    straddling = f"{body}\n\n## References\n\n{entries}{appendix}"
    rows = [("d:p0", body), ("d:p1", straddling), ("d:p2", "It is reported per week.")]
    pieces = body_pieces(rows)
    assert [i for i, _, _ in pieces] == [0, 1, 1, 2]
    assert all("Smith" not in rows[i][1][a:b] for i, a, b in pieces)
    hits = find_passages([("dm", "drift metric")], [(k, "d", t) for k, t in rows])["dm"]
    assert [h.text for h in hits] == ["A drift metric is a measure of change over time."]


def test_the_defining_sentence_ranks_first_and_is_strong():
    hits = find_passages([("kd", "knowledge distillation")], CHUNKS)["kd"]
    top = hits[0]
    assert top.text.startswith("Knowledge distillation refers to")  # heading cut off the front
    assert top.form == "defining" and top.opens
    evidence = passage_evidence(top)
    assert evidence["grade"] == "strong"
    assert any("opens with the term" in r for r in evidence["reasons"])


def test_a_definition_shape_the_sentence_is_not_about_is_not_strong():
    """ "… within SPECTER is an item of future work" has the shape and says nothing."""
    chunks = [
        (
            "d:p0",
            "d",
            "Exploring how to use the full text within SPECTER is an item of "
            "future work. We call our model SPECTER, which learns paper embeddings.",
        )
    ]
    hits = find_passages([("s", "specter")], chunks)["s"]
    forms = {h.form: passage_evidence(h)["grade"] for h in hits}
    assert forms["coined"] == "strong"
    assert forms["defining"] == "some"


def test_et_al_does_not_end_a_sentence():
    spans = sentence_spans(PAPER)
    assert spans[0].endswith("closely.")
    assert "Hinton et al. (2015)" in spans[0]


def test_a_sentence_cut_by_the_chunk_boundary_is_not_offered():
    text = (
        "tail of the previous chunk's sentence ends here. "
        "A complete sentence about cre sits here. "
        "And this one is cut off by the"
    )
    assert sentence_spans(text) == ["A complete sentence about cre sits here."]


def test_reference_entries_and_title_blocks_are_not_prose():
    text = (
        "Information Retrieval, volume 14, issue five, pages 14(5):441-465, in 2011. "
        "Some Title Here Author One"
        + AST
        + " Author Two"
        + DAGGER
        + " wrote this line about re-ranking. "
        "Re-ranking reorders a candidate list with a stronger model."
    )
    assert sentence_spans(text) == ["Re-ranking reorders a candidate list with a stronger model."]


def test_nothing_after_the_references_heading_counts_as_a_mention():
    """A bibliography title ("Efficient … re-ranking for large web datasets.") reads as prose one
    sentence at a time; only its place in the document gives it away."""
    body = "The model reorders a candidate list with a stronger scorer. " * 20
    bibliography = (
        NL
        + "## References"
        + NL
        + "Efficient and effective spam filtering and re-ranking for large web datasets."
    )
    chunks = [("d:p0", "d", body), ("d:p1", "d", bibliography)]
    assert find_passages([("r", "re-ranking")], chunks) == {}
    assert find_usages([("r", "re-ranking")], chunks) == {}


def test_a_first_mention_is_a_usage_not_a_candidate():
    """On the user's labels a first mention defined the term 3 times in 45
    (definition_labels_2026-09-22.md): it shows how the library uses a word, so it is kept apart
    from the options, and a sentence shaped as a definition is never offered as a usage."""
    hits = find_passages([("kd", "knowledge distillation")], CHUNKS)["kd"]
    assert {h.form for h in hits} == {"defining"}
    assert all("We compress" not in h.text for h in hits)
    uses = find_usages([("kd", "knowledge distillation")], CHUNKS)["kd"]
    # two mentions each; the tie goes to the lower document id
    assert [(u.document_id, u.doc_rank) for u in uses] == [("paper", 1), ("survey", 2)]
    assert uses[0].text.startswith("We compress the ranker")
    assert uses[1].text == "Knowledge distillation is often combined with pruning."
    assert not {u.text for u in uses} & {h.text for h in hits}
    assert find_usages([("kd", "knowledge distillation")], CHUNKS, per_concept=1)["kd"] == uses[:1]


def test_denoted_as_a_notation_is_not_coining():
    chunks = [
        ("d:p0", "d", "Expansion on top of BM25 is popular (usually denoted as BM25 + RM3).")
    ]
    hits = find_passages([("b", "bm25")], chunks).get("b", [])
    assert all(h.form != "coined" for h in hits)


def test_a_concept_that_appears_nowhere_gets_nothing_and_an_empty_library_is_fine():
    assert find_passages([("x", "quantum chromodynamics")], CHUNKS) == {}
    assert find_passages([("x", "anything")], []) == {}


# ============================================================
# The store: nothing overwrites anything
# ============================================================


def _concept(session, cid="kd", label="knowledge distillation", taken_on=True):
    """A vocabulary row and the two documents CHUNKS belongs to. ``taken_on`` makes it a concept
    (on the graph); ``False`` leaves it a term (ADR-054)."""
    session.add(Concept(id=cid, label=label, kind="concept", graph_include=taken_on))
    session.add(
        Document(
            id="survey",
            filename="s.pdf",
            source_original="s",
            doc_hash="1",
            format="pdf",
            title="A survey",
        )
    )
    session.add(
        Document(id="paper", filename="p.pdf", source_original="p", doc_hash="2", format="pdf")
    )
    session.flush()


def test_extraction_is_idempotent_and_never_touches_a_decision(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
    first = extract_definitions(apply=True, chunks=CHUNKS)
    assert first.n_added >= 2
    with session_scope() as s:
        rows = s.execute(select(ConceptDefinition)).scalars().all()
        choose_definition(s, rows[0].id)
        dismiss_definition(s, rows[1].id)
        chosen_id, dismissed_id = rows[0].id, rows[1].id
    again = extract_definitions(apply=True, chunks=CHUNKS)
    assert again.n_added == 0
    with session_scope() as s:
        assert s.get(ConceptDefinition, chosen_id).status == "chosen"
        assert s.get(ConceptDefinition, dismissed_id).status == "dismissed"


def test_dry_run_writes_nothing(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
    result = extract_definitions(chunks=CHUNKS)
    assert result.n_hits >= 2 and not result.applied
    with session_scope() as s:
        assert s.execute(select(ConceptDefinition)).scalars().all() == []


def test_a_terms_passages_are_found_and_never_stored(temp_db):
    """ADR-054: stored candidates belong to concepts. A term is not read by default; named, or
    with the whole vocabulary asked for, its passages come back and nothing is written — even
    with ``apply``."""
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s, taken_on=False)

    default = extract_definitions(apply=True, chunks=CHUNKS)
    assert (default.n_concepts, default.n_hits, default.n_added) == (0, 0, 0)

    named = extract_definitions(concept_ids=["kd"], apply=True, chunks=CHUNKS)
    assert named.n_terms == 1 and named.n_hits >= 2 and named.n_added == 0
    assert len(named.hits["kd"]) == named.n_hits

    widened = extract_definitions(include_terms=True, chunks=CHUNKS)
    assert widened.n_terms == 1 and widened.n_hits == named.n_hits

    with session_scope() as s:
        assert s.execute(select(ConceptDefinition)).scalars().all() == []


def test_a_mixed_list_stores_the_concepts_passages_only(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        # Same label on purpose: the two rows find the same passages, so only being taken on
        # can explain which of them is stored.
        s.add(
            Concept(id="term", label="knowledge distillation", kind="concept", graph_include=False)
        )

    run = extract_definitions(concept_ids=["kd", "term"], apply=True, chunks=CHUNKS)
    assert run.n_terms == 1 and run.hits["term"]
    with session_scope() as s:
        owners = {r.concept_id for r in s.execute(select(ConceptDefinition)).scalars()}
    assert owners == {"kd"}


def test_a_term_shows_unsaved_passages_and_refuses_a_write(temp_db):
    """Opening a term still shows what the library says: the passages found on request are listed
    under an ``unsaved:`` id, and a definition write is refused until the term is taken on."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import (
        UNSAVED_PREFIX,
        NotAConceptError,
        require_concept,
    )

    with session_scope() as s:
        _concept(s, taken_on=False)
        s.add(Concept(id="field", label="Physics", kind="domain"))
    hits = extract_definitions(concept_ids=["kd"], chunks=CHUNKS).hits["kd"]

    with session_scope() as s:
        bare = load_definitions(s, "kd")
        assert bare.is_concept is False and bare.candidates == () and bare.extracted is False

        view = load_definitions(s, "kd", unsaved=hits)
        assert len(view.candidates) == len(hits) and view.extracted is True
        assert all(c.id.startswith(UNSAVED_PREFIX) for c in view.candidates)
        assert all(c.status == "suggested" and c.source == "passage" for c in view.candidates)
        assert {c.document_title for c in view.candidates} <= {"A survey", "p.pdf"}

        with pytest.raises(NotAConceptError, match="is a term"):
            require_concept(s, "kd")
        for missing in ("field", "nope"):
            with pytest.raises(NotAConceptError, match="no concept"):
                require_concept(s, missing)

    # Taking it on is all it needs: the same row then accepts a definition.
    with session_scope() as s:
        s.get(Concept, "kd").graph_include = True
    with session_scope() as s:
        require_concept(s, "kd")
        assert load_definitions(s, "kd").is_concept is True


def test_unsaved_passages_do_not_repeat_what_is_stored(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
    run = extract_definitions(apply=True, chunks=CHUNKS)
    with session_scope() as s:
        view = load_definitions(s, "kd", unsaved=run.hits["kd"])
        assert len(view.candidates) == run.n_added
        assert not any(c.id.startswith("unsaved:") for c in view.candidates)


def test_writing_your_own_keeps_the_previous_choice_beside_it(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        first = add_user_definition(s, "kd", "A teacher model trains a smaller student.")
        second = add_user_definition(s, "kd", "Compressing a model by imitation.")
        assert s.get(Concept, "kd").definition == "Compressing a model by imitation."
        assert s.get(ConceptDefinition, first.id).status == "suggested"  # kept, not replaced
        assert second.status == "chosen"
        # the same words twice are one candidate, not two
        again = add_user_definition(s, "kd", "Compressing a model by imitation.")
        assert again.id == second.id
        assert len(s.execute(select(ConceptDefinition)).scalars().all()) == 2
        with pytest.raises(DefinitionError):
            add_user_definition(s, "kd", "   ")


def test_undo_walks_back_one_step_at_a_time(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        write_passages(s, find_passages([("kd", "knowledge distillation")], CHUNKS))
        passage = s.execute(select(ConceptDefinition)).scalars().first()
        mine = add_user_definition(s, "kd", "My own words.")
        choose_definition(s, passage.id)  # step 2: switch to the passage
        dismiss_definition(s, passage.id)  # step 3: dismiss it — no definition left
        assert s.get(Concept, "kd").definition is None

        undo_last(s, "kd")  # back to step 2: the passage chosen
        assert s.get(ConceptDefinition, passage.id).status == "chosen"
        assert s.get(Concept, "kd").definition == passage.text
        undo_last(s, "kd")  # back to step 1: my own words chosen
        assert s.get(ConceptDefinition, mine.id).status == "chosen"
        assert s.get(Concept, "kd").definition == "My own words."
        undo_last(s, "kd")  # back to nothing chosen
        assert s.get(Concept, "kd").definition is None
        assert undo_last(s, "kd") is None  # nothing left to undo
        # every candidate is still there
        assert len(s.execute(select(ConceptDefinition)).scalars().all()) >= 2


def test_restore_brings_a_dismissed_candidate_back(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        row = add_user_definition(s, "kd", "Words.", choose=False)
        dismiss_definition(s, row.id)
        restore_definition(s, row.id)
        assert s.get(ConceptDefinition, row.id).status == "suggested"
        with pytest.raises(DefinitionError):
            restore_definition(s, row.id)  # only a dismissed one can be restored


def test_the_mirror_always_matches_the_chosen_candidate(temp_db):
    """`Concept.definition` is read by the merge text and the semantic layer; it must never say
    something the chosen candidate does not."""
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        write_passages(s, find_passages([("kd", "knowledge distillation")], CHUNKS))
        rows = s.execute(select(ConceptDefinition)).scalars().all()
        for row in rows:
            choose_definition(s, row.id)
            chosen = (
                s.execute(select(ConceptDefinition).where(ConceptDefinition.status == "chosen"))
                .scalars()
                .all()
            )
            assert [c.id for c in chosen] == [row.id]
            assert s.get(Concept, "kd").definition == row.text
        events = s.execute(select(ConceptDefinitionEvent)).scalars().all()
        assert [e.action for e in events] == ["chose"] * len(rows)


def test_the_read_model_orders_candidates_and_says_when_evidence_is_thin(temp_db):
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        _concept(s)
        s.add(Concept(id="lonely", label="quantum chromodynamics", kind="concept"))
        s.add(Concept(id="field", label="Physics", kind="domain"))
        write_passages(s, find_passages([("kd", "knowledge distillation")], CHUNKS))
        view = load_definitions(s, "kd")
        assert view is not None and not view.thin and view.extracted
        assert view.candidates[0].grade == "strong"
        assert view.candidates[0].document_title == "A survey"
        assert view.candidates[0].chunk_key == "survey:p0"
        lonely = load_definitions(s, "lonely")
        assert lonely is not None and lonely.thin and not lonely.extracted
        assert load_definitions(s, "field") is None  # a taxonomy field is not a concept
        assert load_definitions(s, "nope") is None


# ============================================================
# Nothing else can lose a definition
# ============================================================


def test_the_boot_migration_turns_an_old_definition_into_a_chosen_candidate(temp_db):
    from doc_assistant.db.migrations import _migrate_legacy_definitions
    from doc_assistant.db.session import session_scope

    with session_scope() as s:
        s.add(Concept(id="old", label="dbs", kind="concept", definition="Deep brain stimulation."))
        s.add(Concept(id="none", label="beta", kind="concept"))
    assert _migrate_legacy_definitions(temp_db) is not None
    assert _migrate_legacy_definitions(temp_db) is None  # idempotent
    with session_scope() as s:
        rows = s.execute(select(ConceptDefinition)).scalars().all()
        assert [(r.concept_id, r.source, r.status, r.text) for r in rows] == [
            ("old", "user", "chosen", "Deep brain stimulation.")
        ]
        assert json.loads(rows[0].provenance_json) == {"legacy": True}
        # writing a new one keeps the old one beside it, one undo away
        add_user_definition(s, "old", "A neurosurgical therapy.")
        undo_last(s, "old")
        assert s.get(Concept, "old").definition == "Deep brain stimulation."


def test_add_concept_goes_through_the_candidates(temp_db):
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.concept_skeleton import add_concept

    cid = add_concept("pddl", definition="A planning language.")
    add_concept("pddl", definition="The Planning Domain Definition Language.")
    with session_scope() as s:
        rows = (
            s.execute(select(ConceptDefinition).where(ConceptDefinition.concept_id == cid))
            .scalars()
            .all()
        )
        assert sorted((r.text, r.status) for r in rows) == [
            ("A planning language.", "suggested"),
            ("The Planning Domain Definition Language.", "chosen"),
        ]


# ============================================================
# The one-concept path: the keyword index picks the documents
# ============================================================


def _mini_index(tmp_path, docs):
    """A real on-disk keyword index over ``{doc_hash: [parent texts]}`` — one child per parent."""
    from doc_assistant.answer.sparse_index import SparseIndex

    pages = [
        (text, {"doc_hash": h, "parent_index": i, "parent_text": text})
        for h, parents in docs.items()
        for i, text in enumerate(parents)
    ]
    path = tmp_path / "sparse_index.sqlite3"
    SparseIndex.build(path, "fp", iter(pages)).close()
    return path


def test_the_keyword_index_picks_the_documents_including_hyphenated_forms(temp_db, tmp_path):
    """`actor-critic` is one word to the index and a mention of `actor` to the matcher; the prefix
    query keeps the two in agreement (357 of 357 concepts identical to a full read, 2026-09-21)."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import chunks_mentioning

    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2"), ("d3", "h3")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )
    index = _mini_index(
        tmp_path,
        {
            "h1": ["An actor chooses an action.", "Second block of d1."],
            "h2": ["We train in an actor-critic set-up."],
            "h3": ["Nothing relevant here."],
        },
    )
    chunks = chunks_mentioning(["actor"], index_file=index)
    assert chunks is not None
    assert sorted({doc for _, doc, _ in chunks}) == ["d1", "d2"]
    assert ("d1:p1", "d1", "Second block of d1.") in chunks  # the whole document, not just hits
    assert chunks_mentioning(["missing phrase"], index_file=index) == []
    assert chunks_mentioning(["actor"], index_file=tmp_path / "absent.sqlite3") is None


def test_a_page_of_mentioning_documents_reads_only_its_own_text(temp_db, tmp_path):
    """The documents that use the word most first, each once over the pages; one a graph counted
    and the index cannot name comes last; a figure's block neither picks nor is read."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import page_mentioning

    with session_scope() as s:
        for n in "1234":
            s.add(
                Document(
                    id=f"d{n}",
                    filename=f"d{n}.pdf",
                    source_original=f"d{n}",
                    doc_hash=f"h{n}",
                    format="pdf",
                )
            )
    index = _mini_index(
        tmp_path,
        {
            "h1": ["An actor acts."],
            "h2": ["An actor-critic.", "The actor.", "Nothing here."],
            "h3": ["Nothing relevant."],
            "h4": ["The a c t o r is broken."],
        },
    )

    def page(start, **kw):
        found = page_mentioning(["actor"], start=start, size=1, index_file=index, **kw)
        assert found is not None and {d for _, d, _ in found.prose} == set(found.documents)
        return found.documents, len(found.prose), found.documents_matched

    assert page(0) == (["d2"], 3, 2)  # the whole document, not only its matching blocks
    assert page(1) == (["d1"], 1, 2)
    assert page(2) == ([], 0, 2)
    assert page(2, also={"d4", "d1", "gone"}) == (["d4"], 1, 3)
    assert page_mentioning([], start=0, size=5, index_file=index).documents == []
    assert page_mentioning(["actor"], start=0, size=5, index_file=tmp_path / "absent") is None


def test_the_keyword_index_is_asked_every_way_a_label_can_join_its_words(temp_db, tmp_path):
    """KI-63: the index keeps "SSp-bfd" whole and splits "cosine similarity" in two, so a label is
    asked with spaces and with hyphens — the same rule as the mention matcher."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import _index_phrases, chunks_mentioning

    assert _index_phrases("ssp bfd") == ['"ssp bfd"*', '"ssp-bfd"*']
    assert _index_phrases("cosine-similarity") == ['"cosine similarity"*', '"cosine-similarity"*']
    assert len(_index_phrases("a b c d e f g h")) == 2  # past the bound: all spaces, all hyphens
    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2"), ("d3", "h3")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )
    index = _mini_index(
        tmp_path,
        {
            "h1": ["Six Cre lines in SSp-bfd were imaged."],
            "h2": ["Scores by cosine similarity between the two."],
            "h3": ["Nothing relevant here."],
        },
    )
    assert {doc for _, doc, _ in chunks_mentioning(["ssp bfd"], index_file=index) or []} == {"d1"}
    found = chunks_mentioning(["cosine-similarity"], index_file=index) or []
    assert {doc for _, doc, _ in found} == {"d2"}


def test_a_defining_sentence_is_found_when_the_text_joins_the_words_otherwise():
    """KI-63: the definition shapes read the form as the matcher does."""
    chunks = [
        (
            "a:p0",
            "a",
            "Cosine similarity is a measure of the angle between two vectors in a space.",
        )
    ]
    hits = find_passages([("cs", "cosine-similarity")], chunks)["cs"]
    assert hits[0].form == "defining" and hits[0].opens


def test_the_keyword_index_reads_prose_and_not_figure_blocks(temp_db, tmp_path):
    """The index is retrieval's, so it holds a block per described figure: a caption, a model's
    description and a copy of the citing passage. Such a block neither picks a document nor comes
    back as one of its parents (ROADMAP 97) — the same rule as the full read."""
    from doc_assistant.answer.sparse_index import SparseIndex
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import chunks_mentioning

    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )

    def prose(doc_hash: str, index: int, text: str) -> tuple[str, dict[str, object]]:
        return text, {"doc_hash": doc_hash, "parent_index": index, "parent_text": text}

    def figure(doc_hash: str, index: int, own: str, cited: str) -> tuple[str, dict[str, object]]:
        return own, {
            "doc_hash": doc_hash,
            "parent_index": index,
            "parent_text": f"{own}\n\n---\n\n{cited}",
            "chunk_type": "figure",
            "figure_id": f"{doc_hash}-f1",
        }

    pages = [
        prose("h1", 0, "An actor chooses an action."),
        prose("h1", 1, "Second block of d1."),
        figure("h1", 2, "Figure 2. The diagram shows an actor.", "An actor chooses an action."),
        prose("h2", 0, "Nothing relevant here."),
        # d2 says "actor" nowhere in its own words: only the description of its figure does.
        figure("h2", 1, "Figure 1. An actor stands on the left.", "Nothing relevant here."),
    ]
    index = tmp_path / "sparse_index.sqlite3"
    SparseIndex.build(index, "fp", iter(pages)).close()

    for top_docs in (None, 5):
        chunks = chunks_mentioning(["actor"], index_file=index, top_docs=top_docs)
        assert chunks == [
            ("d1:p0", "d1", "An actor chooses an action."),
            ("d1:p1", "d1", "Second block of d1."),
        ]


def test_a_tie_between_documents_does_not_depend_on_read_order():
    one = [
        ("b:p0", "b", "The pose is held for the whole of the recording session."),
        ("a:p0", "a", "Each pose is scored by the tracker on every frame it sees."),
    ]
    forward = [u.document_id for u in find_usages([("p", "pose")], one)["p"]]
    backward = [u.document_id for u in find_usages([("p", "pose")], list(reversed(one)))["p"]]
    assert forward == backward == ["a", "b"]  # one mention each: the lower id ranks first


def test_an_address_block_is_not_a_first_mention_but_a_year_is_still_prose():
    text = (
        "Neuroanatomy goes viral! Born, Department of Neurobiology, Harvard Medical School, "
        "220 Longwood Ave., Boston, MA 02115, USA. "
        "Researchers at the Institute showed in 2015 that viral tracers cross synapses."
    )
    assert sentence_spans(text) == [
        "Researchers at the Institute showed in 2015 that viral tracers cross synapses."
    ]


def test_a_sentence_that_names_the_term_is_strong_even_with_the_term_last():
    chunks = [
        (
            "d:p0",
            "d",
            "Feeding the query and the candidate text into one transformer together is called "
            "a cross-encoder. Segmenting documents into passages for ranking is commonly "
            "referred to as passage retrieval.",
        )
    ]
    for label in ("cross-encoder", "passage retrieval"):
        (hit, *_) = find_passages([("x", label)], chunks)["x"]
        assert hit.form == "named" and passage_evidence(hit)["grade"] == "strong"


def test_a_single_mention_reads_as_once():
    hit = PassageHit(
        concept_id="c",
        text="t",
        document_id="d",
        chunk_key="d:p0",
        form="defining",
        doc_mentions=1,
        doc_rank=2,
    )
    assert "From a document that mentions it once" in passage_evidence(hit)["reasons"]


def test_a_first_mention_stored_before_the_split_is_hidden_unless_chosen(temp_db):
    """Rows written while a first mention was a candidate stay in the table; the options stop
    showing them, and one the user chose stays theirs."""
    from doc_assistant.db.session import session_scope

    evidence = json.dumps(
        {"grade": "some", "reasons": ["The first sentence that uses it"], "form": "first_mention"}
    )
    with session_scope() as s:
        _concept(s)
        old = ConceptDefinition(
            concept_id="kd",
            text="We compress the ranker with knowledge distillation.",
            source="passage",
            provenance_key="paper:p0:old",
            provenance_json=json.dumps({"document_id": "paper", "chunk_key": "paper:p0"}),
            evidence_json=evidence,
            status="suggested",
        )
        s.add(old)
        s.flush()
        view = load_definitions(s, "kd")
        assert view is not None and view.candidates == () and not view.extracted
        choose_definition(s, old.id)
        view = load_definitions(s, "kd")
        assert view is not None and [c.id for c in view.candidates] == [old.id]
        assert view.chosen_id == old.id


def test_the_index_can_return_only_the_documents_that_use_a_label_most(temp_db, tmp_path):
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import chunks_mentioning

    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2"), ("d3", "h3")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )
    index = _mini_index(
        tmp_path,
        {
            "h1": ["The actor moves.", "The actor waits.", "The actor stops."],
            "h2": ["One actor here."],
            "h3": ["An actor acts.", "Another actor rests."],
        },
    )
    chunks = chunks_mentioning(["actor"], index_file=index, top_docs=2)
    assert chunks is not None and sorted({doc for _, doc, _ in chunks}) == ["d1", "d3"]


def test_a_leftover_index_at_zero_documents_matches_nothing(temp_db, tmp_path):
    """KI-82: at 0 documents the pipeline leaves the old index file on disk. The panel must not
    count, rank or read the documents it still names."""
    from doc_assistant.knowledge.definitions import parents_mentioning

    index = _mini_index(tmp_path, {"h1": ["The actor moves."], "h2": ["An actor acts."]})
    read = parents_mentioning(["actor"], index_file=index)
    assert read is not None
    assert (read.documents_matched, read.documents_read, read.prose) == (0, 0, [])
    capped = parents_mentioning(["actor"], index_file=index, top_docs=1)
    assert capped is not None and capped.documents_matched == 0


def test_a_deleted_document_neither_counts_nor_takes_a_top_slot(temp_db, tmp_path):
    """KI-82: a document deleted since the index was built (or re-run to a new hash) still sits in
    the file. It used the most blocks, so it took a `top_docs` slot and the count said 3."""
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import parents_mentioning

    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )
    index = _mini_index(
        tmp_path,
        {
            "gone": ["The actor moves.", "The actor waits.", "The actor stops."],
            "h1": ["One actor here.", "Another actor there."],
            "h2": ["An actor acts."],
        },
    )
    read = parents_mentioning(["actor"], index_file=index, top_docs=1)
    assert read is not None
    assert read.documents_matched == 2
    assert {doc for _, doc, _ in read.prose} == {"d1"}
    whole = parents_mentioning(["actor"], index_file=index)
    assert whole is not None and whole.documents_matched == 2 and whole.documents_read == 2


def test_usage_reads_a_few_documents_and_says_when_it_could_not(temp_db, tmp_path):
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import load_usage

    with session_scope() as s:
        s.add(Concept(id="a", label="actor", kind="concept"))
        s.add(Concept(id="field", label="Robotics", kind="domain"))
        s.add(
            Document(
                id="d1",
                filename="d1.pdf",
                source_original="d1",
                doc_hash="h1",
                format="pdf",
                title="Acting agents",
            )
        )
    index = _mini_index(
        tmp_path,
        {"h1": ["The actor moves to the goal.", "An actor is an agent that acts in a world."]},
    )
    usage = load_usage("a", index_file=index)
    assert usage is not None and usage.available
    (line,) = usage.examples
    assert line.text == "The actor moves to the goal."  # the definition shape is not a usage
    assert line.document_title == "Acting agents" and line.chunk_key == "d1:p0"
    assert line.doc_mentions == 2
    missing = load_usage("a", index_file=tmp_path / "absent.sqlite3")
    assert missing is not None and not missing.available and missing.examples == ()
    assert load_usage("field", index_file=index) is None
    assert load_usage("nope", index_file=index) is None


def test_a_sentence_about_din_is_not_a_candidate_for_din() -> None:
    # ADR-053 decision 3: once the library writes the label dIN, "Din" (the join in "vitamin Din")
    # is another word, so neither its definition-shaped sentence nor its plain use is offered.
    chunks = [
        (
            "n1:p0",
            "n1",
            "The dIN is a descending interneuron that drives swimming in the tadpole.",
        ),
        ("v1:p0", "v1", "Here Din refers to the join made when vitamin D in adults is extracted."),
        ("v2:p0", "v2", "A diet with vitamin Din adults was not studied in this cohort."),
    ]
    folded = _texts(find_passages([("d", "din")], chunks)["d"])
    assert len(folded) == 2  # case-folded, both read as definitions of "din"
    cased = _texts(find_passages([("d", "din")], chunks, written={"d": "dIN"})["d"])
    assert cased == [chunks[0][2]]
    assert find_usages([("d", "din")], chunks[2:]) != {}
    assert find_usages([("d", "din")], chunks[2:], written={"d": "dIN"}) == {}


def test_the_figure_aware_read_keeps_figures_and_says_how_many_documents_matched(
    temp_db, tmp_path
):
    """`parents_mentioning`: a document is chosen by a match in a figure's text as well, its
    figure parents come back beside the prose ones, and the count of matching documents is the
    index's, whatever `top_docs` keeps."""
    from doc_assistant.answer.sparse_index import SparseIndex
    from doc_assistant.db.session import session_scope
    from doc_assistant.knowledge.definitions import parents_mentioning

    with session_scope() as s:
        for doc_id, doc_hash in (("d1", "h1"), ("d2", "h2"), ("d3", "h3")):
            s.add(
                Document(
                    id=doc_id,
                    filename=f"{doc_id}.pdf",
                    source_original=doc_id,
                    doc_hash=doc_hash,
                    format="pdf",
                )
            )

    def prose(doc_hash: str, index: int, text: str) -> tuple[str, dict[str, object]]:
        return text, {"doc_hash": doc_hash, "parent_index": index, "parent_text": text}

    def figure(doc_hash: str, index: int, own: str) -> tuple[str, dict[str, object]]:
        return own, {
            "doc_hash": doc_hash,
            "parent_index": index,
            "parent_text": f"{own}\n\n---\n\nThe passage that cites it.",
            "chunk_type": "figure",
            "figure_id": f"{doc_hash}-f1",
        }

    pages = [
        prose("h1", 0, "An actor chooses an action."),
        prose("h1", 1, "The actor learns."),
        prose("h2", 0, "Nothing relevant here."),
        figure("h2", 1, "Figure 1. An actor stands on the left."),
        prose("h3", 0, "One actor here."),
    ]
    index = tmp_path / "sparse_index.sqlite3"
    SparseIndex.build(index, "fp", iter(pages)).close()

    read = parents_mentioning(["actor"], index_file=index)
    assert read is not None
    assert (read.documents_read, read.documents_matched) == (3, 3)
    assert ("d2:p0", "d2", "Nothing relevant here.") in read.prose  # chosen by its figure
    assert read.figures == [
        (
            "d2:p1",
            "d2",
            "Figure 1. An actor stands on the left.\n\n---\n\nThe passage that cites it.",
        )
    ]

    capped = parents_mentioning(["actor"], index_file=index, top_docs=1)
    assert capped is not None
    assert (capped.documents_read, capped.documents_matched) == (1, 3)
    assert {doc for _, doc, _ in capped.prose} == {"d1"}  # the most matching blocks
    assert parents_mentioning(["actor"], index_file=tmp_path / "absent.sqlite3") is None
