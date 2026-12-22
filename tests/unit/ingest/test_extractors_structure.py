"""What the non-PDF readers keep of a document's structure (2026-12-07, the per-format cleaning).

Each test pins one behaviour the format measure (`evals/ingestion/measure/text_formats.py`,
scored against truth notes written before any reader ran) moved: the ODT reader's rewrite for
KI-103, DOCX notes, tracked changes, content controls and heading styles, the HTML page's own
content, tables as grids in HTML and EPUB, MathML read once, EPUB spine order. Fixtures are built
here with the same libraries `test_extractors_formats.py` uses, so what went in sits next to what
must come out; the public set is what shows the readers survive other producers' files.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from doc_assistant.ingest.extractors import (
    STYLED_HEADING_MAX_WORDS,
    extract_docx,
    extract_epub,
    extract_html,
    extract_odt,
)

# ============================================================
# ODT (KI-103: headings, styled runs and notes were dropped)
# ============================================================


def _odt(path: Path, build) -> Path:  # type: ignore[no-untyped-def]
    from odf.opendocument import OpenDocumentText

    doc = OpenDocumentText()
    build(doc)
    doc.save(str(path))
    return path


def test_odt_keeps_headings_and_every_styled_run(tmp_path: Path) -> None:
    from odf.text import A, H, P, S, Span

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        doc.text.addElement(H(outlinelevel=2, text="Results"))
        p = P()
        p.addText("Body with ")
        p.addElement(Span(text="bold words"))
        p.addText(" and a ")
        p.addElement(A(href="https://example.org", text="link"))
        p.addElement(S(c=3))
        p.addText("then more.")
        doc.text.addElement(p)

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert md.splitlines()[0] == "## Results"
    assert "Body with bold words and a link then more." in md


def test_odt_reads_heading_styles_and_the_title(tmp_path: Path) -> None:
    from odf.style import Style
    from odf.text import P

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        title = Style(name="Title", family="paragraph")
        h3 = Style(name="Heading_20_3", displayname="Heading 3", family="paragraph")
        doc.styles.addElement(title)
        doc.styles.addElement(h3)
        doc.text.addElement(P(stylename=title, text="A Report"))
        doc.text.addElement(P(stylename=h3, text="Methods in brief"))
        doc.text.addElement(P(text="Body."))

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert md.split("\n\n")[:3] == ["# A Report", "### Methods in brief", "Body."]


def test_odt_note_leaves_a_mark_and_its_text_follows_the_paragraph(tmp_path: Path) -> None:
    from odf.text import Note, NoteBody, NoteCitation, P

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        p = P()
        p.addText("A claim")
        note = Note(noteclass="footnote", id="ftn1")
        note.addElement(NoteCitation(text="1"))
        body = NoteBody()
        body.addElement(P(text="The source of the claim."))
        note.addElement(body)
        p.addElement(note)
        p.addText(" goes on.")
        doc.text.addElement(p)
        doc.text.addElement(P(text="Next paragraph."))

    parts = extract_odt(_odt(tmp_path / "a.odt", build)).split("\n\n")
    assert parts == ["A claim[^1] goes on.", "[^1]: The source of the claim.", "Next paragraph."]


def test_odt_leaves_out_deleted_text_comments_and_the_contents_page(tmp_path: Path) -> None:
    from odf.namespaces import TEXTNS, XMLNS
    from odf.office import Annotation
    from odf.text import ChangedRegion, Deletion, IndexBody, P, TableOfContent, TrackedChanges

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        changes = TrackedChanges()
        region = ChangedRegion(qattributes={(XMLNS, "id"): "ct1", (TEXTNS, "id"): "ct1"})
        deletion = Deletion()
        deletion.addElement(P(text="DELETED TEXT"))
        region.addElement(deletion)
        changes.addElement(region)
        doc.text.addElement(changes)
        toc = TableOfContent(name="Contents")
        index = IndexBody()
        index.addElement(P(text="CONTENTS LINE 3"))
        toc.addElement(index)
        doc.text.addElement(toc)
        p = P(text="Kept text.")
        comment = Annotation()
        comment.addElement(P(text="A REVIEWER COMMENT"))
        p.addElement(comment)
        doc.text.addElement(p)

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert md == "Kept text."


def test_odt_lists_become_items_and_a_grid_table_is_framed(tmp_path: Path) -> None:
    from odf.table import CoveredTableCell, Table, TableCell, TableColumn, TableRow
    from odf.text import List, ListItem, P

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        items = List()
        for word in ("first", "second"):
            item = ListItem()
            item.addElement(P(text=word))
            items.addElement(item)
        doc.text.addElement(items)
        doc.text.addElement(P(text="Table 1. Counts."))
        table = Table(name="T1")
        table.addElement(TableColumn(numbercolumnsrepeated=2))
        for cells in (("Group", "Count"), ("a", "3")):
            row = TableRow()
            for text in cells:
                cell = TableCell()
                cell.addElement(P(text=text))
                row.addElement(cell)
            table.addElement(row)
        row = TableRow()
        merged = TableCell(numbercolumnsspanned=2)
        merged.addElement(P(text="total 3"))
        row.addElement(merged)
        row.addElement(CoveredTableCell())
        table.addElement(row)
        doc.text.addElement(table)

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert "- first\n\n- second" in md
    assert "Table 1. Counts.\n<!-- table:odt:table=1:begin -->" in md
    assert "<!-- table-extracted-by: odt table=1 -->" in md
    assert "| Group | Count |\n| --- | --- |\n| a | 3 |\n| total 3 |  |" in md


def test_odt_one_cell_box_gives_its_text_as_blocks(tmp_path: Path) -> None:
    from odf.table import Table, TableCell, TableRow
    from odf.text import P

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        table = Table(name="Box")
        row = TableRow()
        cell = TableCell()
        cell.addElement(P(text="A quotation in a box."))
        row.addElement(cell)
        table.addElement(row)
        doc.text.addElement(table)

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert md == "A quotation in a box."


# ============================================================
# DOCX
# ============================================================

_W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _run_xml(inner: str) -> object:
    from docx.oxml import parse_xml

    return parse_xml(f"<w:r {_W_NS}>{inner}</w:r>")


def _add_footnotes_part(path: Path, notes: dict[int, str]) -> None:
    """Give a saved DOCX a footnotes part (python-docx writes none), with Word's two separators."""
    body = "".join(
        f'<w:footnote w:id="{i}"><w:p><w:r><w:footnoteRef/></w:r>'
        f'<w:r><w:t xml:space="preserve"> {text}</w:t></w:r></w:p></w:footnote>'
        for i, text in notes.items()
    )
    xml = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:footnotes {_W_NS}>'
        '<w:footnote w:type="separator" w:id="-1">'
        "<w:p><w:r><w:separator/></w:r></w:p></w:footnote>"
        '<w:footnote w:type="continuationSeparator" w:id="0"><w:p><w:r><w:continuationSeparator/>'
        f"</w:r></w:p></w:footnote>{body}</w:footnotes>"
    )
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    rels = files["word/_rels/document.xml.rels"].decode("utf-8")
    files["word/_rels/document.xml.rels"] = rels.replace(
        "</Relationships>",
        '<Relationship Id="rIdFn" Target="footnotes.xml" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/footnotes"/></Relationships>',
    ).encode("utf-8")
    types = files["[Content_Types].xml"].decode("utf-8")
    files["[Content_Types].xml"] = types.replace(
        "</Types>",
        '<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.wordprocessingml.footnotes+xml"/></Types>',
    ).encode("utf-8")
    files["word/footnotes.xml"] = xml.encode("utf-8")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)


def test_docx_footnote_leaves_a_mark_and_its_text_follows_the_paragraph(tmp_path: Path) -> None:
    from docx import Document

    doc = Document()
    p = doc.add_paragraph("A claim")
    p._p.append(_run_xml('<w:footnoteReference w:id="7"/>'))
    p.add_run(" goes on.")
    doc.add_paragraph("Next paragraph.")
    path = tmp_path / "a.docx"
    doc.save(str(path))
    _add_footnotes_part(path, {7: "The source of the claim."})

    parts = extract_docx(path).split("\n\n")
    assert parts == ["A claim[^1] goes on.", "[^1]: The source of the claim.", "Next paragraph."]


def test_docx_reads_tracked_insertions_and_never_deleted_text(tmp_path: Path) -> None:
    from docx import Document
    from docx.oxml import parse_xml

    doc = Document()
    p = doc.add_paragraph("Kept ")
    p._p.append(
        parse_xml(f'<w:ins {_W_NS} w:id="1" w:author="a"><w:r><w:t>added</w:t></w:r></w:ins>')
    )
    p._p.append(
        parse_xml(
            f'<w:del {_W_NS} w:id="2" w:author="a"><w:r><w:delText>GONE</w:delText></w:r></w:del>'
        )
    )
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert extract_docx(path) == "Kept added"


def test_docx_text_box_follows_its_paragraph_once(tmp_path: Path) -> None:
    from docx import Document

    mc = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
    box = "<w:txbxContent><w:p><w:r><w:t>Boxed note.</w:t></w:r></w:p></w:txbxContent>"
    doc = Document()
    p = doc.add_paragraph("Anchor paragraph.")
    p._p.append(
        _run_xml(
            f'<mc:AlternateContent {mc}><mc:Choice Requires="wps">{box}</mc:Choice>'
            f"<mc:Fallback>{box}</mc:Fallback></mc:AlternateContent>"
        )
    )
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert extract_docx(path).split("\n\n") == ["Anchor paragraph.", "Boxed note."]


def test_docx_heading_levels_beyond_three_and_the_title(tmp_path: Path) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading("A Report", level=0)  # the Title style
    doc.add_heading("Fourth level", level=4)
    doc.add_paragraph("Body.")
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert extract_docx(path).split("\n\n") == ["# A Report", "#### Fourth level", "Body."]


def test_docx_caption_or_paragraph_in_a_heading_style_stays_text(tmp_path: Path) -> None:
    from docx import Document

    long_message = " ".join(["word"] * (STYLED_HEADING_MAX_WORDS + 1))
    doc = Document()
    doc.add_heading("Table 1. Values by group", level=2)
    doc.add_heading(long_message, level=3)
    doc.add_heading("A real section", level=2)
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert extract_docx(path).split("\n\n") == [
        "Table 1. Values by group",
        long_message,
        "## A real section",
    ]


def test_docx_reads_content_controls_but_not_the_contents_page(tmp_path: Path) -> None:
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml import parse_xml

    doc = Document()
    doc.styles.add_style("toc 1", WD_STYLE_TYPE.PARAGRAPH)
    doc.add_paragraph("Introduction 3", style="toc 1")
    gallery = (
        f'<w:sdt {_W_NS}><w:sdtPr><w:docPartObj><w:docPartGallery w:val="Table of Contents"/>'
        "</w:docPartObj></w:sdtPr><w:sdtContent><w:p><w:r><w:t>Methods 5</w:t></w:r></w:p>"
        "</w:sdtContent></w:sdt>"
    )
    field = (
        f"<w:sdt {_W_NS}><w:sdtPr/><w:sdtContent><w:p><w:r><w:t>Text in a template field.</w:t>"
        "</w:r></w:p></w:sdtContent></w:sdt>"
    )
    body = doc.element.body
    body.insert(len(body) - 1, parse_xml(gallery))
    body.insert(len(body) - 1, parse_xml(field))
    path = tmp_path / "a.docx"
    doc.save(str(path))
    assert extract_docx(path) == "Text in a template field."


def _docx_bold_lines(path: Path, *, styled_headings: int) -> Path:
    from docx import Document

    doc = Document()
    # A caption and a whole paragraph in a heading style are text: they never count as headings.
    doc.add_heading("Table 1. Values by group", level=2)
    doc.add_heading(" ".join(["word"] * (STYLED_HEADING_MAX_WORDS + 1)), level=3)
    for n in range(styled_headings):
        doc.add_heading(f"Styled heading {n + 1}", level=1)
    doc.add_paragraph().add_run("Methods").bold = True
    doc.add_paragraph("Body text of the section.")
    doc.add_paragraph().add_run("Figure 1").bold = True  # a caption label
    doc.add_paragraph().add_run("Table SPM.1. Objectives").bold = True  # a report's own numbers
    doc.add_paragraph().add_run("Thank you!").bold = True  # an exclamation, not a title
    mixed = doc.add_paragraph()
    mixed.add_run("Partly bold").bold = True
    mixed.add_run(" lead-in")
    doc.save(str(path))
    return path


def test_docx_with_no_heading_style_reads_its_bold_lines_as_headings(tmp_path: Path) -> None:
    md = extract_docx(_docx_bold_lines(tmp_path / "a.docx", styled_headings=0))
    assert md.split("\n\n")[2:] == [
        "## Methods",
        "Body text of the section.",
        "Figure 1",
        "Table SPM.1. Objectives",
        "Thank you!",
        "Partly bold lead-in",
    ]


def test_docx_with_one_styled_heading_still_reads_its_bold_lines(tmp_path: Path) -> None:
    """One styled heading divides nothing: the bold lines are the document's sections."""
    md = extract_docx(_docx_bold_lines(tmp_path / "a.docx", styled_headings=1))
    headings = [part for part in md.split("\n\n") if part.startswith("#")]
    assert headings == ["# Styled heading 1", "## Methods"]


def test_docx_divided_by_heading_styles_leaves_its_bold_lines_as_text(tmp_path: Path) -> None:
    md = extract_docx(_docx_bold_lines(tmp_path / "a.docx", styled_headings=2))
    assert "\n\nMethods\n\n" in md and "## Methods" not in md


def _docx_italic_lines(path: Path, *, with_bold_sections: bool) -> Path:
    from docx import Document

    doc = Document()
    if with_bold_sections:
        doc.add_paragraph().add_run("Methods").bold = True
    doc.add_paragraph().add_run("Genotyping").italic = True
    doc.add_paragraph("Legs were genotyped at nine loci.")
    doc.add_paragraph().add_run("Please list every author").italic = True  # guidance, then a
    doc.add_paragraph().add_run("Is the design reproducible?").italic = True  # second italic
    doc.add_paragraph().add_run("Add three keywords").italic = True  # then a table
    doc.add_table(rows=1, cols=2)
    doc.add_paragraph().add_run("Fill in the form").italic = True  # then a bold section
    doc.add_paragraph().add_run("Results").bold = with_bold_sections
    doc.add_paragraph().add_run("An aside in italics.").italic = True  # a sentence
    doc.add_paragraph("Closing text.")
    doc.save(str(path))
    return path


def test_docx_reads_an_italic_line_opening_body_text_as_a_subsection(tmp_path: Path) -> None:
    md = extract_docx(_docx_italic_lines(tmp_path / "a.docx", with_bold_sections=True))
    headings = [part for part in md.split("\n\n") if part.startswith("#")]
    assert headings == ["## Methods", "### Genotyping", "## Results"]


def test_docx_with_no_bold_sections_leaves_its_italic_lines_as_text(tmp_path: Path) -> None:
    md = extract_docx(_docx_italic_lines(tmp_path / "a.docx", with_bold_sections=False))
    assert not [part for part in md.split("\n\n") if part.startswith("#")]
    assert md.startswith("Genotyping\n\n")


@pytest.mark.parametrize(("styled_headings", "is_heading"), [(0, True), (1, True), (2, False)])
def test_odt_reads_bold_lines_as_headings_unless_its_styles_divide_it(
    tmp_path: Path, styled_headings: int, is_heading: bool
) -> None:
    from odf.style import Style, TextProperties
    from odf.text import H, P, Span

    def build(doc) -> None:  # type: ignore[no-untyped-def]
        bold = Style(name="Strong", family="text")
        bold.addElement(TextProperties(fontweight="bold"))
        doc.automaticstyles.addElement(bold)
        for n in range(styled_headings):
            doc.text.addElement(H(outlinelevel=1, text=f"Styled {n + 1}"))
        heading = P()
        heading.addElement(Span(stylename=bold, text="Results"))
        doc.text.addElement(heading)
        doc.text.addElement(P(text="Body text of the section."))
        mixed = P()
        mixed.addElement(Span(stylename=bold, text="Note"))
        mixed.addText(" that this is prose.")
        doc.text.addElement(mixed)

    md = extract_odt(_odt(tmp_path / "a.odt", build))
    assert md.split("\n\n")[styled_headings:] == [
        "## Results" if is_heading else "Results",
        "Body text of the section.",
        "Note that this is prose.",
    ]


# ============================================================
# HTML
# ============================================================


def _html(tmp_path: Path, body: str) -> str:
    path = tmp_path / "a.html"
    path.write_text(
        f"<html><head><title>T</title></head><body>{body}</body></html>", encoding="utf-8"
    )
    return extract_html(path)


def test_html_heading_text_stays_on_its_heading_line(tmp_path: Path) -> None:
    md = _html(
        tmp_path,
        "<h2>\n   Data protection\n  in schools</h2><h3>I.<br/>PHYSICAL MEANING</h3><h2> </h2>",
    )
    assert md.splitlines() == ["## Data protection in schools", "", "### I. PHYSICAL MEANING"]


def test_html_reads_main_with_the_title_block_above_it(tmp_path: Path) -> None:
    prose = " ".join(["Body prose of the page."] * 10)
    md = _html(
        tmp_path,
        '<div class="cookie">COOKIE BANNER</div>'
        "<header><div><h1>The Title</h1><p>25 May 2026</p></div>"
        f"</header><div><main><p>{prose}</p></main></div><div>RELATED LINKS</div>",
    )
    assert md.startswith("# The Title\n")
    assert "25 May 2026" in md and "Body prose" in md
    assert "COOKIE" not in md and "RELATED" not in md


def test_html_reads_the_whole_page_when_main_is_a_small_part(tmp_path: Path) -> None:
    prose = " ".join(["Body prose outside the marked main."] * 10)
    md = _html(tmp_path, f"<main><p>A short main.</p></main><div><p>{prose}</p></div>")
    assert "A short main." in md and "outside the marked main" in md


def test_html_drops_asides_landmarks_and_hidden_parts_but_keeps_notes(tmp_path: Path) -> None:
    prose = " ".join(["Body prose."] * 20)
    md = _html(
        tmp_path,
        f"<main><p>{prose}</p><aside>SHARE BUTTONS</aside>"
        '<div role="navigation">ON THIS PAGE</div>'
        "<div hidden>HIDDEN TEXT</div></main>"
        '<aside role="doc-footnote">1 A footnote outside main.</aside>',
    )
    assert "A footnote outside main." in md
    for furniture in ("SHARE", "ON THIS PAGE", "HIDDEN"):
        assert furniture not in md


def test_html_data_table_becomes_a_framed_grid(tmp_path: Path) -> None:
    md = _html(
        tmp_path,
        "<table><caption>Table 2. Scores</caption><tr><th>Model</th><th>Score</th></tr>"
        '<tr><td>A</td><td>0.91</td></tr><tr><td colspan="2">n = 40</td></tr></table>',
    )
    assert "Table 2. Scores\n<!-- table:html:table=1:begin -->" in md
    assert "| Model | Score |\n| --- | --- |\n| A | 0.91 |\n| n = 40 |  |" in md


def test_html_equation_laid_out_as_a_table_is_not_a_grid(tmp_path: Path) -> None:
    rows = "".join(
        f'<tr><td><math alttext="x_{i}"><mi>x</mi></math></td>'
        f'<td><math alttext="=y_{i}"><mo>=</mo>'
        f"</math></td></tr>"
        for i in (1, 2)
    )
    md = _html(tmp_path, f"<table>{rows}</table>")
    assert "table:html" not in md
    assert "$x_1$" in md and "$=y_2$" in md


def test_html_math_is_read_once_as_its_tex(tmp_path: Path) -> None:
    md = _html(
        tmp_path,
        '<p>A factor of <math alttext="3/2"><mn>3</mn><mo>/</mo><mn>2</mn>'
        '<annotation encoding="application/x-tex">3/2</annotation></math> applies.</p>'
        '<math display="block" alttext="E=mc^2"><mi>E</mi></math>',
    )
    assert "A factor of $3/2$ applies." in md
    assert "$$E=mc^2$$" in md
    assert md.count("3") == 1


# ============================================================
# EPUB
# ============================================================


def _epub(
    path: Path, chapters: list[tuple[str, str]], spine_order: list[int], title: str = "A Book"
) -> Path:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("id-structure-test")
    book.set_title(title)
    book.set_language("en")
    items = []
    for i, (name, body) in enumerate(chapters):
        item = epub.EpubHtml(title=name, file_name=f"c{i}.xhtml", lang="en")
        item.content = f"<html><body>{body}</body></html>"
        book.add_item(item)
        items.append(item)
    book.toc = tuple(items)
    book.spine = ["nav", *(items[i] for i in spine_order)]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(path), book)
    return path


def test_epub_reads_the_spine_in_reading_order(tmp_path: Path) -> None:
    path = _epub(
        tmp_path / "a.epub",
        [
            ("Two", "<h2>Chapter Two</h2><p>Second.</p>"),
            ("One", "<h2>Chapter One</h2><p>First.</p>"),
        ],
        spine_order=[1, 0],
    )
    md = extract_epub(path)
    assert md.index("Chapter One") < md.index("Chapter Two")


def test_epub_title_is_not_repeated_when_a_heading_says_it(tmp_path: Path) -> None:
    path = _epub(
        tmp_path / "a.epub", [("Front", "<h1>A Book</h1><p>Text.</p>")], [0], title="A Book"
    )
    assert extract_epub(path).count("A Book") == 1


def test_epub_numbers_its_tables_across_documents(tmp_path: Path) -> None:
    grid = "<table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table>"
    path = _epub(tmp_path / "a.epub", [("A", grid), ("B", grid)], [0, 1])
    md = extract_epub(path)
    assert "<!-- table-extracted-by: epub table=1 -->" in md
    assert "<!-- table-extracted-by: epub table=2 -->" in md


@pytest.mark.filterwarnings("error::bs4.XMLParsedAsHTMLWarning")
def test_epub_chapters_are_parsed_as_xml(tmp_path: Path) -> None:
    """A formula written with a namespace prefix is one formula, not a line per symbol; and what an
    XML parser would drop or stop at (a named entity, an unclosed tag) is still read."""
    body = (
        "<h2>Energy</h2><p>Here <m:math xmlns:m='http://www.w3.org/1998/Math/MathML'>"
        "<m:mi>q</m:mi><m:mo>=</m:mo><m:mn>2</m:mn></m:math> holds.</p>"
        "<p>caf&eacute;&nbsp;&mdash; first<br>second<p>The end &amp; after"
    )
    md = extract_epub(_epub(tmp_path / "a.epub", [("One", body)], [0]))
    assert "Here q = 2 holds." in md
    assert "caf\u00e9\u00a0\u2014 first" in md
    assert "second" in md and "The end & after" in md


# --- contents pages written into a book (the cleaning plan, next 1) --------------------------- #


def test_epub_leaves_out_a_contents_page_written_into_the_book(tmp_path: Path) -> None:
    contents = (
        "<h2>Contents</h2><table>"
        '<tr><td><a href="c1.xhtml">Chapter One</a></td></tr>'
        '<tr><td><a href="c2.xhtml#start">Chapter Two</a></td></tr>'
        '<tr><td><a href="c3.xhtml">Chapter Three</a></td></tr></table>'
    )
    path = _epub(
        tmp_path / "a.epub",
        [
            ("Front", "<div>" + contents + "</div><p>A preface that stays.</p>"),
            ("One", "<h2>Chapter One</h2><p>First.</p>"),
            ("Two", "<h2>Chapter Two</h2><p>Second.</p>"),
            ("Three", "<h2>Chapter Three</h2><p>Third.</p>"),
        ],
        [0, 1, 2, 3],
    )
    md = extract_epub(path)
    assert "Contents" not in md
    assert md.count("Chapter One") == 1 and "A preface that stays." in md


def test_epub_keeps_a_sentence_with_two_cross_references(tmp_path: Path) -> None:
    # Two links, mostly link words: a cross-reference, not a contents page.
    para = '<p>See <a href="c1.xhtml">Chapter Two</a> and <a href="c1.xhtml">Chapter Five</a>.</p>'
    path = _epub(tmp_path / "a.epub", [("A", para), ("B", "<p>Body.</p>")], [0, 1])
    assert "See Chapter Two and Chapter Five." in extract_epub(path)


def test_epub_keeps_a_list_of_web_links(tmp_path: Path) -> None:
    # Links out of the book (a reading list) are content, however many there are.
    items = "".join(f'<li><a href="https://example.org/{i}">Source {i}</a></li>' for i in range(5))
    path = _epub(tmp_path / "a.epub", [("A", f"<ul>{items}</ul>")], [0])
    assert "Source 4" in extract_epub(path)


def test_links_into_the_book_read_relative_to_the_document() -> None:
    from doc_assistant.ingest.extractors import _links_into_the_book

    docs = {"OEBPS/c1.xhtml", "OEBPS/text/c2.xhtml"}
    assert _links_into_the_book("#top", "OEBPS/c1.xhtml", docs)
    assert _links_into_the_book("text/c2.xhtml#s", "OEBPS/c1.xhtml", docs)
    assert _links_into_the_book("../c1.xhtml", "OEBPS/text/c2.xhtml", docs)
    assert not _links_into_the_book("https://example.org/c1.xhtml", "OEBPS/c1.xhtml", docs)
    assert not _links_into_the_book("missing.xhtml", "OEBPS/c1.xhtml", docs)
