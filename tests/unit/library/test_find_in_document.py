"""Guard tests for *find in this paper* (`library.find_in_document`, ROADMAP 127).

Pure over invented text and invented printed words; one test reads a PDF written here."""

from __future__ import annotations

from pathlib import Path

import pytest

from doc_assistant.library import find_in_document as find
from doc_assistant.library.page_marks import PageWord

PAPER = (
    "<!-- page:1 -->\n# On **Rings**\n\nA _detached_ ring sits\naround the core. "
    "See [the paragraph](https://example.org/rings).\n"
    "<!-- page:2 -->\n\n"
    "<!-- page:3 -->\nRings, rings and RINGS. Schrödinger and Łukasz agree.\n"
)


def _prepared(tmp_path: Path, text: str, name: str = "a.md") -> find._Prepared:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return find._prepared(path, path.stat().st_mtime_ns)


def test_one_line_a_page_with_its_count(tmp_path: Path) -> None:
    got = find.search("d", _prepared(tmp_path, PAPER), "ring", pages=True)
    assert (got.state, got.pages, got.total) == ("found", True, 5)
    assert [(line.page, line.count) for line in got.lines] == [(1, 2), (3, 3)]
    assert got.lines[0].match == "Ring"
    assert got.lines[0].wide_before is None
    assert got.pages_without_text == 1  # said, since the words could be there


@pytest.mark.parametrize(
    ("query", "total"),
    [
        ("detached ring", 1),  # across the mark that ends the emphasis
        ("sits around", 1),  # across a line
        ("  SITS   around ", 1),
        ("schrodinger", 1),
        ("Schrödinger", 1),
        ("lukasz", 0),  # the stroke is not an accent: the letter is another letter
        ("graph", 0),  # inside "paragraph", which does not start with it
        ("example.org", 0),  # an address the page does not print
        ("a.c", 0),  # a query is words, never a pattern
    ],
)
def test_what_matches(tmp_path: Path, query: str, total: int) -> None:
    got = find.search("d", _prepared(tmp_path, PAPER), query, pages=True)
    assert got.total == total
    assert got.state == ("found" if total else "none")


@pytest.mark.parametrize("query", ["", " ", "r", ". ,"])
def test_too_little_to_look_for(tmp_path: Path, query: str) -> None:
    got = find.search("d", _prepared(tmp_path, PAPER), query, pages=True)
    assert (got.state, got.total, got.lines) == ("too_short", 0, [])


def test_without_pages_each_place_is_a_line_with_its_text(tmp_path: Path) -> None:
    text = "ring " * (find.PLACES_KEPT + 5)
    got = find.search("d", _prepared(tmp_path, text), "ring", pages=True)
    assert not got.pages
    assert got.total == find.PLACES_KEPT + 5  # the total is all of them
    assert len(got.lines) == find.PLACES_KEPT
    assert got.lines[100].wide_after is not None
    assert len(got.lines[100].wide_after) > len(got.lines[100].after)


def test_a_line_is_cut_at_words(tmp_path: Path) -> None:
    words = " ".join(f"word{i:03}" for i in range(60))
    got = find.search("d", _prepared(tmp_path, words), "word030", pages=False)
    line = got.lines[0]
    assert line.before.startswith("…word") and line.after.endswith("…")
    assert f"{line.before.strip('…')}{line.match}{line.after.strip('…')}" in words


def test_a_text_read_again_is_searched_again(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text("old words", encoding="utf-8")
    assert find.search("d", find._prepared(path, 1), "new", pages=False).total == 0
    path.write_text("new words", encoding="utf-8")
    assert find.search("d", find._prepared(path, 2), "new", pages=False).total == 1


def test_contents_dots_are_one_mark_and_the_readers_own_lines_are_gone() -> None:
    contents = "1.2 Rings . . . . . . . 14\n1.3 Cores........15"
    assert find.plain(contents) == "1.2 Rings … 14 1.3 Cores … 15"
    marker = "**----- {} of picture text -----**<br>"
    figure = marker.format("Start") + "Multi-Head<br>" + marker.format("End")
    assert find.plain(figure) == "Multi-Head"
    assert find.plain("and so on... then e.g. this") == "and so on... then e.g. this"


def test_folding_keeps_every_place() -> None:
    text = "Éa ﬁn ß İx 文 Ångström"
    assert len(find.fold(text)) == len(text)
    assert find.fold("Ångström") == "angstrom"


def _words(*lines: str) -> list[PageWord]:
    return [
        PageWord((10.0 * i, 20.0 * n, 10.0 * i + 9, 20.0 * n + 12), word, (0, n))
        for n, line in enumerate(lines)
        for i, word in enumerate(line.split())
    ]


def test_a_word_cut_at_a_lines_end_is_one_word() -> None:
    words = _words("a deta-", "ched ring, a self-", "made input")
    assert find.match_printed(words, "detached ring") == [[1, 2, 3]]
    assert find.match_printed(words, "in put") == []
    assert find.match_printed(words, "made") == []  # joined to "self"


def test_a_match_is_marked_on_each_line_it_is_on() -> None:
    words = _words("one two", "three four")
    [match] = find.match_printed(words, "two three")
    assert len(find._line_boxes(words, match)) == 2


def test_the_places_on_a_pages_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pymupdf

    from doc_assistant.library import source_view

    path = tmp_path / "rings.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=800)
        page.insert_text((40, 80), "A detached ring")
        page.insert_text((40, 600), "Another RING here")
        pdf.new_page(width=400, height=800)
        pdf.save(path)

    class View:
        available, pageable = True, True

        def __init__(self) -> None:
            self.path = str(path)

    monkeypatch.setattr(source_view, "get_source_view", lambda _id: View())
    mark = find.words_on_page("d", 1, "ring")
    assert mark is not None and mark.state == "marked"
    assert len(mark.areas) == 2
    assert all(0 <= v <= 1 for area in mark.areas for v in area)
    assert mark.top is not None and mark.top < 0.12
    empty = find.words_on_page("d", 2, "ring")
    assert empty is not None and (empty.state, empty.areas) == ("not_found", [])
    assert find.words_on_page("d", 3, "ring") is None
