"""The library's text is held once, and handed out a document at a time (KI-18)."""

from __future__ import annotations

import gc
import weakref
from typing import Any

import chromadb
import pytest

from doc_assistant.knowledge import concept_skeleton as cs
from doc_assistant.knowledge import epistemics
from doc_assistant.knowledge.library_text import LibraryText, by_document


def test_passages_come_by_document_in_reading_order_every_time() -> None:
    text = LibraryText()
    broken = "half a pair " + chr(0xD83D)  # what a broken extraction can leave
    for doc, index, passage in (("b", 0, "b0"), ("a", 10, "a10"), ("a", 2, broken), ("a", 2, "x")):
        text.add(doc, index, passage)
    expected = [[("a:p2", "a", broken), ("a:p10", "a", "a10")], [("b:p0", "b", "b0")]]
    assert list(text.documents()) == expected
    assert list(by_document(text)) == expected
    assert list(text) == [p for doc in expected for p in doc] == list(text)
    assert len(text) == 3


def test_a_plain_list_is_grouped_by_document_too() -> None:
    rows = [("b:p0", "b", "1"), ("a:p0", "a", "2"), ("b:p1", "b", "3")]
    assert list(by_document(rows)) == [[rows[0], rows[2]], [rows[1]]]
    assert list(by_document([])) == []


class _Row(dict[str, Any]):
    """A metadata row the test can watch being let go."""


@pytest.mark.parametrize("reader", ["presence", "parents", "flat"])
def test_a_reader_lets_each_page_of_the_store_go(
    reader: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All the rows together are what ran out of memory first."""
    pages: list[list[weakref.ref[_Row]]] = []
    most_held = 0

    class _Collection:
        def get(self, limit: int, offset: int, **_kwargs: object) -> dict[str, list[object]]:
            nonlocal most_held
            gc.collect()
            most_held = max(most_held, sum(any(r() is not None for r in page) for page in pages))
            n = limit if len(pages) < 4 else 1
            rows = [
                _Row(document_id="d", parent_index=i, chunk_index=i, parent_text="t")
                for i in range(offset, offset + n)
            ]
            pages.append([weakref.ref(r) for r in rows])
            ids = [str(i) for i in range(offset, offset + n)]
            return {"ids": ids, "metadatas": list(rows), "documents": ["t"] * n}

    class _Client:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_collection(self, _name: str) -> _Collection:
            return _Collection()

    monkeypatch.setattr(chromadb, "PersistentClient", _Client)
    read = {
        "presence": cs.load_presence_inputs,
        "parents": epistemics.load_pc_parent_chunks,
        "flat": epistemics.load_doc_chunks,
    }[reader]
    n_rows = sum(1 for _ in read())
    assert n_rows == sum(len(page) for page in pages)
    assert len(pages) == 5
    assert most_held <= 1  # the page just read, while the next is asked for
