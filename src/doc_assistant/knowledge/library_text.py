"""The library's prose, read one document at a time and as often as needed.

A graph build goes over the whole library twice: once to learn how each form is written, once to
count it. Holding every passage as rows in memory, and then a folded copy, a sentence-split copy
and a copy without the reference lists beside them, is what failed first as a library grew (KI-18).
:class:`LibraryText` keeps one copy, as UTF-8, and hands out one document's passages at a time, so
whatever a reader makes of a document lives only as long as that document is being read.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

#: ``(chunk_key, document_id, text)``: one passage, under its ADR-4 key ``"{document_id}:p{N}"``.
Passage = tuple[str, str, str]


class LibraryText:
    """Every prose passage of the library, in the order of the document ids.

    Iterating gives the passages; :meth:`documents` gives them one document at a time, each in
    reading order. Both can be asked again and again."""

    def __init__(self) -> None:
        self._documents: dict[str, dict[int, bytes]] = {}

    def add(self, document_id: str, parent_index: int, text: str) -> None:
        """Keep one passage. The first text given for a place stands, as ``prose_parents`` has it:
        the store repeats a parent's text on each of its children."""
        passages = self._documents.setdefault(document_id, {})
        if parent_index not in passages:
            # UTF-8, because one curly quote doubles a passage's size as a string. A stray half of
            # a surrogate pair, which a broken extraction can leave, is carried through.
            passages[parent_index] = text.encode("utf-8", "surrogatepass")

    def __len__(self) -> int:
        return sum(len(passages) for passages in self._documents.values())

    def documents(self) -> Iterator[list[Passage]]:
        # By key, not by id alone: the order the sorted rows of `prose_parents` have.
        for document_id in sorted(self._documents, key=lambda d: f"{d}:"):
            passages = self._documents[document_id]
            yield [
                (
                    f"{document_id}:p{index}",
                    document_id,
                    passages[index].decode("utf-8", "surrogatepass"),
                )
                for index in sorted(passages)
            ]

    def __iter__(self) -> Iterator[Passage]:
        for passages in self.documents():
            yield from passages


def by_document(passages: Iterable[Passage]) -> Iterator[list[Passage]]:
    """``passages`` one document at a time, in the order the documents first appear."""
    if isinstance(passages, LibraryText):
        yield from passages.documents()
        return
    grouped: dict[str, list[Passage]] = {}
    for passage in passages:
        grouped.setdefault(passage[1], []).append(passage)
    yield from grouped.values()
