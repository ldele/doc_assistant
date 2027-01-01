"""A reference list read between two presses on a PDF's pages (ADR-077).

The PDFs are drawn here, line by line, so where each entry starts is known exactly. The public
papers' own lists are measured by `evals.ingestion.measure marked-lists`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import pymupdf
import pytest

from doc_assistant.ingest.marked_list import (
    MarkedList,
    MarkError,
    Pages,
    Press,
    Row,
    entry_starts,
    guess_columns,
    join_rows,
    read_marked,
    same_opening,
    spots,
)

W, H = 600, 800
LEFT, RIGHT = 50, 320
NAMES = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy", "Juniper")

#: x, baseline, text, size
Line = tuple[float, float, str, float]


@contextmanager
def pdf(*pages: Sequence[Line]) -> Iterator[Pages]:
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=W, height=H)
        for x, y, text, size in lines:
            page.insert_text((x, y), text, fontsize=size)
    data = doc.tobytes()
    doc.close()
    with pymupdf.open(stream=data, filetype="pdf") as made:
        yield Pages(made)


def at(x: float, y: float, page: int = 1) -> Press:
    """A press on the middle of the line whose baseline is ``y``."""
    return Press(page, (x + 10) / W, (y - 3) / H)


def numbered(x: float, y: float, first: int, last: int) -> list[Line]:
    """Entries of two lines each, 10 points apart, the second line set in."""
    out: list[Line] = []
    for n in range(first, last + 1):
        name = NAMES[n % len(NAMES)]
        out.append((x, y, f"{n}. {name}, A. B. The growth of tree number", 8))
        out.append((x + 14, y + 10, f"{n} in a park. Journal of Trees {n}, 12 ({1990 + n}).", 8))
        y += 20
    return out


def named(x: float, y: float, names: Sequence[str], *, hang: float, gap: float) -> list[Line]:
    """Author-year entries: the second line set in by ``hang``, ``gap`` more before the next."""
    out: list[Line] = []
    for i, name in enumerate(names):
        out.append((x, y, f"{name}, A. B. ({1990 + i}). The growth of the", 8))
        out.append((x + hang, y + 10, f"{name.lower()} in a park. Journal of Trees 4, 12.", 8))
        y += 20 + gap
    return out


def numbers(found: MarkedList) -> list[str | None]:
    return [c.number for c in found.citations]


def test_two_columns_are_read_one_after_the_other() -> None:
    with pdf(numbered(LEFT, 100, 1, 6) + numbered(RIGHT, 100, 7, 12)) as pages:
        assert guess_columns(pages, 1) == 2
        found = read_marked(pages, at(LEFT, 100), at(RIGHT, 200), 2)
    assert numbers(found) == [str(n) for n in range(1, 13)]
    assert found.numbered
    assert [page for page, _ in found.areas] == [1, 1]
    assert found.citations[0].year == 1991
    assert all(c.extraction_method == "marked" for c in found.citations)


def test_the_wrong_columns_show_in_the_count() -> None:
    with pdf(numbered(LEFT, 100, 1, 6) + numbered(RIGHT, 100, 7, 12)) as pages:
        found = read_marked(pages, at(LEFT, 100), at(RIGHT, 200), 1)
    assert len(found.citations) < 12


def test_a_list_over_two_pages_leaves_the_running_head_out() -> None:
    head = (LEFT, 40, "Journal of Trees 12 (2020)", 8)
    one = [head, *numbered(LEFT, 600, 1, 8), (300, 780, "4", 8)]
    two = [head, *numbered(LEFT, 60, 9, 12), (300, 780, "5", 8)]
    with pdf([head, (LEFT, 100, "Some text.", 10)], one, two) as pages:
        found = read_marked(pages, at(LEFT, 600, 2), at(LEFT, 120, 3), 1)
    assert numbers(found) == [str(n) for n in range(1, 13)]
    assert not any("Journal of Trees 12 (2020)" in c.raw_text for c in found.citations)


@pytest.mark.parametrize(("hang", "gap"), [(12, 0), (0, 6)], ids=["set in", "spaced"])
def test_a_list_without_numbers(hang: float, gap: float) -> None:
    lines = named(LEFT, 100, NAMES, hang=hang, gap=gap)
    last = lines[-2][1]
    with pdf(lines) as pages:
        found = read_marked(pages, at(LEFT, 100), at(LEFT, last), 1)
    assert [c.raw_text.split(",")[0] for c in found.citations] == list(NAMES)
    assert not found.numbered


@pytest.mark.parametrize(
    "lines",
    [
        numbered(LEFT, 100, 1, 10),
        named(LEFT, 100, NAMES, hang=12, gap=0),
        named(LEFT, 100, NAMES, hang=0, gap=6),
    ],
    ids=["numbered", "set in", "spaced"],
)
def test_the_list_ends_with_the_entry_pressed_whatever_follows(lines: list[Line]) -> None:
    """The entry pressed can have another below it: a list may go on with what is not wanted."""
    fifth = lines[8][1]
    with pdf(lines) as pages:
        found = read_marked(pages, at(LEFT, 100), at(LEFT, fifth), 1)
    assert len(found.citations) == 5
    assert found.areas[-1][1][3] < (fifth + 16) / H


def test_what_follows_the_list_is_not_its_last_entry() -> None:
    lines = named(LEFT, 100, NAMES[:5], hang=12, gap=0)
    lines += [(LEFT, 230, "Acknowledgements", 8), (LEFT, 240, "We thank the park, 2020.", 8)]
    with pdf(lines) as pages:
        found = read_marked(pages, at(LEFT, 100), at(LEFT, 180), 1)
    assert len(found.citations) == 5
    assert "thank" not in found.citations[-1].raw_text


def test_text_in_another_size_over_a_column_is_not_the_list() -> None:
    """Frontiers sets *Funding* and the like over the second column of the list."""
    other = [(RIGHT, 100 + 12 * i, f"Funding statement, line {i} of 2020.", 11) for i in range(6)]
    lines = named(LEFT, 100, NAMES[:5], hang=0, gap=6)
    lines += other + named(RIGHT, 200, NAMES[5:], hang=0, gap=6)
    with pdf(lines) as pages:
        found = read_marked(pages, at(LEFT, 100), at(RIGHT, 304), 2)
    assert [c.raw_text.split(",")[0] for c in found.citations] == list(NAMES)


def test_a_press_on_an_entrys_second_line_means_that_entry() -> None:
    with pdf(numbered(LEFT, 100, 1, 6)) as pages:
        found = read_marked(pages, at(LEFT, 100), at(LEFT + 14, 210), 1)
        again = read_marked(pages, found.first, found.last, 1)
    assert numbers(found) == ["1", "2", "3", "4", "5", "6"]
    assert found.last_words.startswith("6. Ginkgo")
    assert (again.first, again.last) == (found.first, found.last)


def test_places_that_cannot_be_read_say_why() -> None:
    with pdf(numbered(LEFT, 100, 1, 6), []) as pages:
        with pytest.raises(MarkError, match="before the first"):
            read_marked(pages, at(LEFT, 180), at(LEFT, 100), 1)
        with pytest.raises(MarkError, match="no words"):
            read_marked(pages, at(LEFT, 100), at(LEFT, 100, 2), 1)
        with pytest.raises(MarkError, match="outside"):
            read_marked(pages, at(LEFT, 100), at(LEFT, 100, 9), 1)
        assert spots(pages, 2, 1) == []


def test_an_entry_broken_over_two_columns_is_one_spot() -> None:
    lines = numbered(LEFT, 100, 1, 5) + numbered(RIGHT, 120, 6, 9)
    broken = [*lines[:-8], (RIGHT, 100, "a second page of notes, 14.", 8), *lines[-8:]]
    with pdf([(LEFT, 80, "References", 12), *broken]) as pages:
        found = spots(pages, 1, 2)
    assert [s.text.split(".")[0] for s in found] == ["References", *(str(n) for n in range(1, 10))]
    assert len(found[5].boxes) == 2
    assert all(0 <= v <= 1 for s in found for box in s.boxes for v in box)


def row(text: str) -> Row:
    return Row(1, 0, (0, 0, 1, 1), text, 8)


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        (("a transfor-", "mation of"), "a transformation of"),
        (("a well-", "known case"), "a well-known case"),
        (("Fitzsimmons-", "Craft EE"), "Fitzsimmons-Craft EE"),
        (("_Journal of Compu-_", "_tation_ 4"), "_Journal of Computation_ 4"),
        (("pp. 12\u2013", "15."), "pp. 12\u201315."),
        (("https://doi.org/10.", "1038/s41586"), "https://doi.org/10.1038/s41586"),
        (("sub\u00ad", "ject"), "subject"),
    ],
)
def test_lines_are_joined_as_they_read(lines: tuple[str, ...], joined: str) -> None:
    assert join_rows([row(t) for t in lines], {"well-known"}) == joined


def test_keys_in_brackets_open_entries() -> None:
    texts = ["[AS17] Advani, M.", "more, 2017.", "[VWB16] Veit, A.", "2016.", "[ZK+15] Zhu, Y."]
    rows = [Row(1, 0, (0, 10.0 * i, 50, 10.0 * i + 8), t, 8) for i, t in enumerate(texts)]
    assert entry_starts(rows) == ([0, 2, 4], True)


def test_the_opening_words_tell_whether_a_place_still_holds_its_entry() -> None:
    assert same_opening("1. Alder, A. B. The growth", "1. Alder, A.B. The growth of tree\u2026")
    assert not same_opening("2. Birch, A. B. The growth", "1. Alder, A. B. The growth")
    assert not same_opening("1.", "1.")
