"""The mention finder (``knowledge/mentions.py``, ADR-059): what counts, what is only proposed, and
what is set apart with its reason. Sentences written for these tests; the owner's synthetic set is
scored apart (``local/``, not in the repository)."""

from __future__ import annotations

from doc_assistant.knowledge.mentions import DocumentMention, MentionConcept, find_mentions


def _c(id_: str, label: str, *forms: str, **kw: object) -> MentionConcept:
    return MentionConcept(id_, label, forms, **kw)  # type: ignore[arg-type]


def _found(text: str, *concepts: MentionConcept) -> list[tuple[str, str, str, str]]:
    """(concept, role, how, the words) of every mention, in reading order."""
    ms = sorted(find_mentions(list(concepts), [text]), key=lambda m: (m.start, m.end))
    return [(m.concept_id, m.role, m.how, text[m.start : m.end]) for m in ms]


def _counted(text: str, *concepts: MentionConcept) -> list[str]:
    return [words for _c, role, _h, words in _found(text, *concepts) if role == "counts"]


def test_nothing_to_find_finds_nothing() -> None:
    assert find_mentions([], ["Some text."]) == []
    assert find_mentions([_c("a", "dense retrieval")], []) == []
    assert find_mentions([_c("a", "dense retrieval")], [""]) == []


def test_a_form_its_plural_and_its_possessive_count() -> None:
    text = "A reranker helps. Two rerankers help more. The reranker's cost is small."
    got = [(how, w) for _i, role, how, w in _found(text, _c("r", "reranker")) if role == "counts"]
    assert [how for how, _ in got] == ["form", "inflected", "inflected"]


def test_a_form_the_extraction_broke_counts() -> None:
    text = "We study dense re-\ntrieval over passages."
    assert [(r, h) for _i, r, h, _w in _found(text, _c("d", "dense retrieval"))] == [
        ("counts", "repaired")
    ]


def test_a_short_form_counts_in_the_paper_that_spells_it_out_and_nowhere_else() -> None:
    concept = _c("m", "maximum inner product search")
    spelled = "We use maximum inner product search (MIPS). MIPS is fast, and MIPS scales."
    assert _counted(spelled, concept) == ["maximum inner product search", "MIPS", "MIPS"]
    assert _found("MIPS is fast.", concept) == []


def test_a_concepts_short_form_means_what_the_paper_says_it_means() -> None:
    concept = _c("rag", "retrieval-augmented generation", "RAG")
    text = "The recombination activating gene (RAG) is cut. RAG expression falls."
    got = _found(text, concept)
    assert [(role, how) for _i, role, how, _w in got] == [("apart", "other_short")] * 2
    assert _counted("Our RAG pipeline answers questions.", concept) == ["RAG"]


def test_another_wording_of_the_long_form_is_still_the_concept() -> None:
    concept = _c("rnn", "recurrent neural network", "RNN")
    assert "RNN" in _counted("A recurrent neural net (RNN) is deep. The RNN is slow.", concept)
    # Known only by its short form: nothing says the paper means something else.
    alone = _c("lstm", "LSTM")
    assert _counted("We use long short-term memory (LSTM). LSTM helps.", alone)[-1] == "LSTM"


def test_a_longer_concept_keeps_its_own_words() -> None:
    longer, shorter = _c("lm", "language model"), _c("m", "language")
    got = _found("A language model is trained.", longer, shorter)
    assert ("lm", "counts", "form", "language model") in got
    assert not any(c == "m" and role == "counts" for c, role, _h, _w in got)


def test_a_cited_author_is_set_apart() -> None:
    concept = _c("bayes", "Bayes")
    got = _found("As shown before (Bayes, 1763), priors matter.", concept)
    assert [(role, how) for _i, role, how, _w in got] == [("apart", "cited_author")]


def test_a_derived_word_is_proposed_and_not_counted() -> None:
    got = _found("Neuronal activity rises.", _c("n", "neuron"))
    assert [(role, how) for _i, role, how, _w in got] == [("proposes", "derived")]


def test_a_title_in_the_reference_list_is_not_a_mention_of_the_text() -> None:
    text = (
        "We rank passages for a question, and then we read the best of them. "
        * 8
        + "\n\n# References\n\n"
        "[1] A. Author and B. Writer. Contrastive learning of sentences. In Proc. ACL, 2020.\n"
        "[2] C. Scholar. Contrastive learning for images. In Proc. ICML, 2021.\n"
        "[3] D. Reader. Ranking passages. In Proc. SIGIR, 2019.\n"
    )
    got = _found(text, _c("cl", "contrastive learning"))
    assert got and {(role, how) for _i, role, how, _w in got} == {("proposes", "in_references")}


def test_a_word_too_general_to_tell_is_set_apart() -> None:
    got = _found("The model is trained. Each model was tested.", _c("m", "model"))
    assert got and all(role == "apart" and how == "too_general" for _i, role, how, _w in got)


def test_mentions_are_cut_where_the_text_has_them() -> None:
    """Offsets are of the passage as given: the view cuts its text with them."""
    passages = ["Nothing here.", "Then “dense retrieval” appears."]
    (m,) = find_mentions([_c("d", "dense retrieval")], passages)
    assert isinstance(m, DocumentMention) and m.passage == 1
    assert passages[1][m.start : m.end] == "dense retrieval"


def test_only_one_concept_can_be_asked_for() -> None:
    concepts = [_c("d", "dense retrieval"), _c("s", "sparse retrieval")]
    text = "Dense retrieval and sparse retrieval differ."
    assert {m.concept_id for m in find_mentions(concepts, [text], only="s")} == {"s"}


def test_what_counts_is_the_same_when_no_proposal_is_asked_for() -> None:
    """A graph build asks without proposals: it must count what the *Mentions* view counts."""
    concepts = [
        _c("n", "neuron"),
        _c("r", "dense retrieval"),
        _c("m", "maximum inner product search"),
        _c("absent", "reading comprehension"),
    ]
    text = (
        "Neurons fire, and neuronal noise stays. Dense retrieval is a retrieval that is dense. "
        "We use maximum inner product search (MIPS). MIPS is fast."
    )
    everything = find_mentions(concepts, [text])
    counted = find_mentions(concepts, [text], proposals=False)
    assert [m for m in everything if m.role == "counts"] == [
        m for m in counted if m.role == "counts"
    ]
    assert {m.how for m in everything} - {m.how for m in counted} == {"derived", "words_apart"}
