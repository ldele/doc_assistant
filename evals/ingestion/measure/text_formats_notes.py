"""Draft the truth note of each file in the public format set (formats/), from its raw markup.

    uv run python -m evals.ingestion.measure.text_formats_notes [FILE ...] [--corpus DIR] [--out DIR]

The note is the truth the format scorer (text_formats.py) reads: title, headings in order, the
first and last sentence of each section, tables (rows x columns), footnotes and endnotes, lists,
and the furniture present, each piece named by a string it contains. It is written before any of
the app's readers runs on the file, and it never imports them: HTML and EPUB are read with
lxml.html / lxml.etree (the app uses BeautifulSoup), DOCX and ODT from their XML parts (the app
uses python-docx and odfpy). What this script cannot know, it leaves to a hand check, which is
recorded in each note's `checked` list: where a page's body starts and which parts of it are
furniture (HTML_SITES below), and which lines of a document without heading styles are headings.

Writes evals/ingestion/truth/text-formats/<format>/<file>.yaml (a file whose licence does not allow
re-hosting its sentences: <corpus>/truth-local/text-formats/), regenerated on every run: never edit
a note. `--out DIR` writes every note there instead, to compare a redraft. The hand
judgements live in evals/ingestion/truth/text-formats/hand.yaml (what was checked, which lines are headings, which
styled headings are not) and are applied while drafting; `hand_edited: true` marks a note that
took any. A hand entry that names no file is reported, so a renamed file cannot lose its checks.
"""

# Moved from the EDA folder on 2026-12-07; the redraft check (every note byte-identical) guards
# its behaviour, so its long lines and loop names were left as written.
# ruff: noqa: E501, B007, E741

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

import yaml
from lxml import etree, html

from .common import COMMITTABLE_LICENCES, MANIFESTS, TRUTH, corpus_root, local_truth

NOTES = TRUTH / "text-formats"

MIN_WORDS, MAX_WORDS = 6, 70
_SENT_END = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]?[A-Z0-9])")
_WS = re.compile(r"\s+")


_INVISIBLE_CHARS = dict.fromkeys(
    map(ord, "\u00ad\ufeff\u200b\u2060")
)  # soft hyphen, BOM, zero-width space, word joiner


def clean(text: str) -> str:
    """Text as a reader sees it: invisible characters out (Covid-NMA has U+FEFF inside words)."""
    return _WS.sub(" ", text.translate(_INVISIBLE_CHARS)).strip()


def sentences(text: str) -> list[str]:
    return [s for s in (clean(x) for x in _SENT_END.split(clean(text))) if s]


def usable(s: str) -> bool:
    n = len(s.split())
    return MIN_WORDS <= n <= MAX_WORDS and "\u27e8math\u27e9" not in s


# ---------------------------------------------------------------- sections from a block stream


class Doc:
    """Blocks in reading order: headings start sections, paragraphs feed the current one."""

    def __init__(self, hand: dict | None = None) -> None:
        self.hand = hand or {}
        self.headings: list[dict] = []
        self.sections: list[dict] = [{"heading": None, "paras": []}]
        self.tables: list[dict] = []
        self.lists = {"lists": 0, "items": 0}
        self.notes: dict[str, list[str]] = {"footnote": [], "endnote": []}
        self.references: list[str] = []
        self.furniture: list[dict] = []
        self.extras: dict = {}
        self.flags: list[str] = []
        self._titled = False

    def heading(self, level: int, text: str, source: str = "markup") -> None:
        text = clean(text)
        if not text:
            return
        if any(re.search(rx, text) for rx in self.hand.get("demote", [])):
            # styled as a heading, not one on the page (captions in Heading 6, a body sentence)
            self.extras.setdefault("demoted_headings", []).append(text[:80])
            self.para(text)
            return
        if any(re.search(rx, text) for rx in self.hand.get("furnish", [])):
            # a heading of the page furniture (the contents page's own heading)
            self.furnish("table of contents", text[:60])
            return
        for r in self.hand.get("relevel", []):
            # the markup's level is not the page's (a sibling section styled Heading 3)
            if re.search(r["pattern"], text):
                level, source = r["level"], f"{source}; level by hand"
                break
        h = {"level": level, "text": text}
        if source != "markup":
            h["source"] = source
        self.headings.append(h)
        self.sections.append({"heading": text, "paras": []})

    def styled_para(self, text: str, bold: bool, italic: bool) -> None:
        """A paragraph with no heading style: a heading if the hand note's rule says so."""
        text = clean(text)
        if not text:
            return
        for p in self.hand.get("promote", []):
            if (clean(p["text"]) == text) if "text" in p else re.search(p["pattern"], text):
                self.heading(p["level"], text, source="hand")
                return
        short = len(text.split()) <= 14 and not text.endswith((".", ",", ";", ":"))
        for key, flag in (("promote_bold", bold), ("promote_italic", italic)):
            rule = self.hand.get(key)
            if (
                rule
                and flag
                and short
                and not any(re.search(rx, text) for rx in rule.get("exclude", []))
            ):
                if rule.get("title_first") and not self._titled:
                    self._titled = True
                    self.heading(0, text, source=f"hand: {key}, title")
                    return
                level = rule.get("level", 1)
                if level == "numbering":
                    m = re.match(r"^(\d+(?:\.\d+)*)[a-z]?\.?\s", text)
                    level = len(m.group(1).split(".")) if m else rule.get("unnumbered", 1)
                self.heading(level, text, source=f"hand: {key}")
                return
        self.para(text)

    def para(self, text: str) -> None:
        text = clean(text)
        if text:
            self.sections[-1]["paras"].append(text)

    def table(self, rows: int, cols: int, first_cell: str, caption: str | None = None) -> None:
        t = {"rows": rows, "cols": cols, "first_cell": clean(first_cell)[:80]}
        if caption:
            t["caption"] = clean(caption)[:120]
        self.tables.append(t)

    def furnish(self, kind: str, text: str) -> None:
        text = clean(text)
        if text and {"kind": kind, "string": text} not in self.furniture:
            self.furniture.append({"kind": kind, "string": text})

    def drop_sections(self, pattern: re.Pattern, kind: str) -> None:
        """Move the sections whose heading matches out of the body, into the furniture."""
        keep = []
        for s in self.sections:
            if s["heading"] and pattern.search(s["heading"]):
                self.furnish(kind, s["heading"][:60])
                firsts = [x for p in s["paras"] for x in sentences(p) if usable(x)]
                if firsts:
                    self.furnish(kind, firsts[0][:80])
                self.headings = [h for h in self.headings if h["text"] != s["heading"]]
            else:
                keep.append(s)
        self.sections = keep

    def sections_out(self) -> list[dict]:
        out = []
        for s in self.sections:
            sents = [x for p in s["paras"] for x in sentences(p)]
            good = [x for x in sents if usable(x)]
            if not s["paras"] and s["heading"] is None:
                continue
            rec = {"heading": s["heading"], "sentences": len(sents)}
            if good:
                rec["first"] = good[0]
                if len(good) > 1:
                    rec["last"] = good[-1]
            out.append(rec)
        return out


def body_text_of(doc: Doc) -> str:
    """Body paragraphs and headings: a furniture string must occur in neither (an outline menu
    repeats the headings, so its entries cannot name furniture)."""
    return " ".join(
        [p for s in doc.sections for p in s["paras"]] + [h["text"] for h in doc.headings]
    ).lower()


def visible_text(e) -> str:
    """An element's text as a page shows it, in order: no script, style or template text, a line
    break at each block element or <br>, nothing added between inline elements."""
    out: list[str] = []

    def rec(n) -> None:
        tag = etree.QName(n).localname.lower() if isinstance(n.tag, str) else ""
        if tag in INVISIBLE or not isinstance(n.tag, str):
            return
        block = tag in BLOCK
        if block or tag == "br":
            out.append("\n")
        out.append(n.text or "")
        for c in n:
            rec(c)
            out.append(c.tail or "")
        if block:
            out.append("\n")

    rec(e)
    return "".join(out)


INVISIBLE = {"script", "style", "noscript", "template"}
BLOCK = {
    "p",
    "div",
    "section",
    "article",
    "aside",
    "header",
    "footer",
    "nav",
    "main",
    "li",
    "ul",
    "ol",
    "dl",
    "dt",
    "dd",
    "table",
    "tr",
    "td",
    "th",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
    "figure",
    "figcaption",
    "caption",
    "pre",
    "form",
    "fieldset",
    "details",
    "summary",
    "address",
    "hr",
}


def vis(e) -> str:
    """visible_text on one line: what a paragraph, heading or note shows."""
    return " ".join(visible_text(e).splitlines())


def distinct_strings(text: str, body: str, k: int = 2) -> list[str]:
    """Up to k short runs of the furniture text that do not occur in the body."""
    out = []
    for piece in re.split(r"[|\n\u00b7\u2022]+|\s{2,}", text):
        piece = clean(piece)
        if 2 <= len(piece.split()) <= 12 and len(piece) >= 8 and piece.lower() not in body:
            out.append(piece)
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------- HTML and EPUB (lxml)

HEAD = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
PARA = {"p", "dd", "blockquote", "figcaption", "caption"}  # `pre` is code: counted, never sampled
NOTE_ROLES = {"doc-footnote": "footnote", "doc-endnote": "endnote"}
EPUB_NOTE = {"footnote": "footnote", "endnote": "endnote", "rearnote": "endnote"}
OPS = "{http://www.idpf.org/2007/ops}type"

# Per site, by hand (2026-12-05, from each page's own markup): the body root, what inside it is
# not body (permalink marks, edit links, toolbars), which tables are data tables, and the
# furniture regions. Each xpath is checked against the page in the note's `checked` list.
FURNITURE_DEFAULT = [
    ("navigation", "//nav | //*[@role='navigation']"),
    ("header", "//header[not(ancestor::article) and not(ancestor::main)] | //*[@role='banner']"),
    ("footer", "//footer[not(ancestor::article)] | //*[@role='contentinfo']"),
    (
        "sidebar",
        "//aside[not(ancestor::article) and not(@role='doc-footnote') and not(contains(@class,'footnote'))]"
        " | //*[@role='complementary']",
    ),
    (
        "cookie banner",
        "//*[contains(translate(@class,'COOKIE','cookie'),'cookie') or contains(translate(@id,'COOKIE','cookie'),'cookie')]",
    ),
    ("breadcrumbs", "//*[contains(@class,'breadcrumb')]"),
]
HTML_SITES: dict[str, dict] = {
    "U01-plos-one.html": {
        "root": "//div[@id='artText'] | //div[contains(@class,'article-text')]",
        "fallback_root": "//main",
    },
    "V04-frontiers.html": {
        "root": "//div[contains(@class,'ArticleContent')]",
        "fallback_root": "//main",
    },
    # LaTeXML: footnotes are spans inside the paragraph; their text is taken out of it as a note.
    "arxiv": {
        "root": "//article[contains(@class,'ltx_document')]",
        "drop": "//*[contains(@class,'ltx_page_navbar')] | //*[contains(@class,'ltx_TOC')]",
        "inline_notes": ".//*[contains(@class,'ltx_note') and contains(@class,'ltx_role_footnote')]",
        "tables": ".//figure[contains(@class,'ltx_table')]//table[contains(@class,'ltx_tabular')]",
    },
    # The reference list is the article's notes (ol.references), not furniture.
    "wikipedia-retrieval-augmented-generation.html": {
        "root": "//div[@id='mw-content-text']",
        "drop": "//*[contains(@class,'mw-editsection')] | //*[contains(@class,'navbox')] | //*[contains(@class,'hatnote')]",
        "extra_furniture": [
            ("navbox", "//*[contains(@class,'navbox')]"),
            ("hatnote", "//*[contains(@class,'hatnote')]"),
        ],
        "literal_furniture": [("edit links", "[edit]")],
        "tables": ".//table[contains(@class,'wikitable')]",
    },
    "python-tutorial-data-structures.html": {
        "root": "//*[@role='main']",
        "drop": "//a[contains(@class,'headerlink')]",
        "literal_furniture": [("permalink mark", "¶")],
    },
    # The title block (h1, the published and updated dates) is a header outside main: body.
    "govuk-data-protection-in-schools.html": {
        "root": "//main",
        "also_body": "//header[contains(@class,'gem-c-inverse-header')]",
        "drop": "//*[contains(@class,'gem-c-contextual-sidebar')]",
    },
}


def site_of(name: str) -> dict:
    if name in HTML_SITES:
        return HTML_SITES[name]
    if "arxiv" in name:
        return HTML_SITES["arxiv"]
    return {}


def math_to_mark(tree) -> None:
    for m in tree.xpath("//*[local-name()='math']"):
        tail = m.tail
        m.clear()
        m.text = "\u27e8math\u27e9"
        m.tail = tail


def walk_html(el, doc: Doc, data_tables: set, in_table: bool = False) -> None:
    for child in el:
        if not isinstance(child.tag, str):
            continue
        tag = etree.QName(child).localname.lower()
        role = (child.get("role") or "").lower()
        ops = (child.get(OPS) or "").split()
        kind = NOTE_ROLES.get(role) or next((EPUB_NOTE[o] for o in ops if o in EPUB_NOTE), None)
        classes = (child.get("class") or "").split()
        if kind is None and "footnote" in classes and tag in ("p", "div", "aside", "section"):
            kind = "footnote"  # Gutenberg's p.footnote / div.footnote (2026-12-05)
        if kind:
            doc.notes[kind].append(clean(vis(child))[:80])
            continue
        if tag in ("script", "style", "noscript", "template"):
            continue
        if tag in HEAD:
            doc.heading(HEAD[tag], vis(child))
            continue
        if tag == "table":
            if child in data_tables:
                rows = child.xpath(".//*[local-name()='tr']")
                cols = max(
                    (
                        sum(
                            int(c.get("colspan", "1") or 1)
                            for c in r
                            if isinstance(c.tag, str) and etree.QName(c).localname in ("td", "th")
                        )
                        for r in rows
                    ),
                    default=0,
                )
                first = next(
                    (
                        clean(vis(c))
                        for c in child.xpath(".//*[local-name()='td' or local-name()='th']")
                        if clean(vis(c))
                    ),
                    "",
                )
                linked = sum(
                    1
                    for r in rows
                    if r.xpath(".//*[local-name()='a'][@href and not(starts-with(@href,'http'))]")
                )
                if rows and cols <= 2 and linked >= 0.6 * len(rows):
                    doc.furnish("table of contents", first[:60])  # Gutenberg's CONTENTS table
                    continue
                if len(rows) < 2 or cols < 2:
                    doc.extras["layout_tables"] = doc.extras.get("layout_tables", 0) + 1
                    walk_html(child, doc, data_tables)  # its text is body, its grid is not data
                    continue
                cap = child.xpath("./*[local-name()='caption']")
                doc.table(len(rows), cols, first, vis(cap[0]) if cap else None)
            else:
                doc.extras["layout_tables"] = doc.extras.get("layout_tables", 0) + 1
                walk_html(child, doc, data_tables)
            continue
        if tag in ("ul", "ol") and "footnotes" in (el.get("class") or "").split():
            for li in child.xpath("./*[local-name()='li']"):
                doc.notes["footnote"].append(clean("".join(li.itertext()))[:80])
            continue
        if (
            tag in ("ol", "ul") and any(c.lower() == "references" for c in classes)
        ) or "ltx_biblist" in classes:
            # a reference list (PLOS and Wikipedia ol.references, Frontiers ul.References, arXiv
            # ul.ltx_biblist): counted apart from explanatory notes
            for li in child.xpath("./*[local-name()='li']"):
                doc.references.append(clean(vis(li))[:80])
            continue
        if tag == "pre":
            doc.extras["code_blocks"] = doc.extras.get("code_blocks", 0) + 1
            continue
        if tag in ("ul", "ol"):
            doc.lists["lists"] += 1
            doc.lists["items"] += len(child.xpath("./*[local-name()='li']"))
            for li in child.xpath("./*[local-name()='li']"):
                txt = "".join(
                    t
                    for t in li.xpath(
                        "./text()|./*[not(local-name()='ul' or local-name()='ol')]//text()"
                    )
                )
                doc.para(txt)
            continue
        if tag in PARA:
            doc.para(vis(child))
            continue
        walk_html(child, doc, data_tables, in_table)


def note_html(path: Path, doc: Doc) -> dict:
    tree = html.parse(str(path))
    math_to_mark(tree)
    site = site_of(path.name)
    title = clean(tree.findtext(".//title") or "")
    root = None
    for key in ("root", "fallback_root"):
        if site.get(key):
            found = tree.xpath(site[key])
            if found:
                root = found[0]
                if key == "fallback_root":
                    doc.flags.append(f"body root fell back to {site[key]}")
                break
    if root is None:
        root = (
            tree.xpath("//main")
            or tree.xpath("//*[@role='main']")
            or tree.xpath("//article")
            or [tree.getroot()]
        )[0]
        doc.flags.append("body root by default rule")
    furniture_specs = FURNITURE_DEFAULT + site.get("extra_furniture", [])
    also = tree.xpath(site["also_body"]) if site.get("also_body") else []
    furniture_els = [
        (k, e)
        for k, xp in furniture_specs
        for e in tree.xpath(xp)
        if not any(e is a or a in e.iterancestors() for a in also)
    ]
    for a in also:
        walk_html(a, doc, set())
    if site.get("inline_notes"):
        for n in root.xpath(site["inline_notes"]):
            content = n.xpath(".//*[contains(@class,'ltx_note_content')]")
            doc.notes["footnote"].append(
                clean("".join((content[0] if content else n).itertext()))[:80]
            )
            parent = n.getparent()
            if parent is not None:
                tail = n.tail or ""
                prev = n.getprevious()
                if prev is not None:
                    prev.tail = (prev.tail or "") + tail
                else:
                    parent.text = (parent.text or "") + tail
                parent.remove(n)
    for xp in [site.get("drop")] if site.get("drop") else []:
        for e in root.xpath(xp.replace("//", ".//")):
            e.getparent().remove(e) if e.getparent() is not None else None
    if site.get("tables"):
        data_tables = set(root.xpath(site["tables"]))
    else:
        data_tables = {
            t for t in root.xpath(".//table") if (t.get("role") or "") != "presentation"
        }
    # furniture regions inside the root are not body: remember their text, then walk without them
    inside = [(k, e) for k, e in furniture_els if root in e.iterancestors() or e is root]
    for _, e in inside:
        if e.getparent() is not None and e is not root:
            e.getparent().remove(e)
    walk_html(root, doc, data_tables)
    body = body_text_of(doc)
    for kind, e in furniture_els:
        for s in distinct_strings(visible_text(e), body):
            doc.furnish(kind, s)
    for kind, s in site.get("literal_furniture", []):
        doc.furnish(kind, s)
    return {"title_metadata": title}


EPUB_FURNITURE_SECTIONS = [
    (re.compile(r"(?i)^the project gutenberg e-?book of"), "licence boilerplate"),
    (re.compile(r"(?i)^the full project gutenberg"), "licence boilerplate"),
    (re.compile(r"(?i)^contents$"), "table of contents"),
]


def note_epub(path: Path, doc: Doc) -> dict:
    z = zipfile.ZipFile(path)
    opf_name = etree.fromstring(z.read("META-INF/container.xml")).xpath(
        "//*[local-name()='rootfile']/@full-path"
    )[0]
    opf = etree.fromstring(z.read(opf_name))
    base = opf_name.rsplit("/", 1)[0] + "/" if "/" in opf_name else ""
    items = {i.get("id"): i for i in opf.xpath("//*[local-name()='item']")}
    title = clean(" ".join(opf.xpath("//*[local-name()='title']/text()")[:1]))
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)
    spine = opf.xpath("//*[local-name()='itemref']")
    nav_docs = 0
    for ref in spine:
        it = items.get(ref.get("idref"))
        if it is None or ("linear" in ref.attrib and ref.get("linear") == "no"):
            continue
        href = base + it.get("href")
        try:
            x = etree.fromstring(z.read(href), parser)
        except KeyError:
            doc.flags.append(f"spine item missing: {href}")
            continue
        if x is None:
            doc.flags.append(f"unparsable: {href}")
            continue
        math_to_mark(x)
        if "nav" in (it.get("properties") or "").split():
            nav_docs += 1
            for s in x.xpath("//*[local-name()='nav']//*[local-name()='a']/text()")[:3]:
                doc.furnish("table of contents", s)
            continue
        body = x.xpath("//*[local-name()='body']")
        if body:
            walk_html(body[0], doc, set(body[0].xpath(".//*[local-name()='table']")))
    # Sections that are the edition's furniture, by heading (2026-12-05, from the books): the
    # Gutenberg header and licence, and a contents page kept in the spine (Gutenberg, Pressbooks).
    for pattern, kind in EPUB_FURNITURE_SECTIONS:
        doc.drop_sections(pattern, kind)
    doc.extras["spine_documents"] = len(spine)
    doc.extras["nav_documents_in_spine"] = nav_docs
    doc.extras["images"] = sum(
        n.lower().endswith((".jpg", ".jpeg", ".png", ".gif", ".svg")) for n in z.namelist()
    )
    return {"title_metadata": title}


# ---------------------------------------------------------------- DOCX (raw WordprocessingML)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def w_text(el) -> str:
    """Text of a paragraph or cell, without text boxes, deleted runs or field codes."""
    out = []
    for e in el.iter(W + "t", W + "tab", W + "br", W + "txbxContent", W + "del"):
        if any(a.tag in (W + "txbxContent", W + "del") for a in e.iterancestors()) or e.tag in (
            W + "txbxContent",
            W + "del",
        ):
            continue
        out.append(e.text or "" if e.tag == W + "t" else " ")
    return "".join(out)


def docx_styles(z: zipfile.ZipFile) -> dict:
    """styleId -> (name, outline level or None, bold), resolved through basedOn."""
    if "word/styles.xml" not in z.namelist():
        return {}
    st = etree.fromstring(z.read("word/styles.xml"))
    raw = {}
    for s in st.iter(W + "style"):
        sid = s.get(W + "styleId")
        name = (
            s.find(W + "name").get(W + "val") if s.find(W + "name") is not None else sid
        ) or sid
        ol = s.find(f"{W}pPr/{W}outlineLvl")
        based = s.find(W + "basedOn")
        b = s.find(f"{W}rPr/{W}b")
        raw[sid] = (
            name,
            int(ol.get(W + "val")) if ol is not None else None,
            based.get(W + "val") if based is not None else None,
            None if b is None else b.get(W + "val") not in ("0", "false"),
        )
    out = {}
    for sid in raw:
        name, ol, based, bold = raw[sid]
        seen, cur = set(), based
        while (ol is None or bold is None) and cur in raw and cur not in seen:
            seen.add(cur)
            _, ol2, cur2, b2 = raw[cur]
            ol = ol if ol is not None else ol2
            bold = bold if bold is not None else b2
            cur = cur2
        out[sid] = (name, ol, bool(bold))
    return out


# A style named as a heading with a level, in any language seen in the set, and custom names such
# as QESHeading1 (Cochrane) that declare no outline level.
HEADING_NAME = re.compile(r"(?i)(?:heading|titre|überschrift|kop|rubrik|título|titolo)\s*([1-9])")


def all_bold(p, style_bold: bool) -> bool:
    runs = [r for r in p.iter(W + "r") if clean("".join(t.text or "" for t in r.iter(W + "t")))]
    if not runs:
        return False
    for r in runs:
        b = r.find(f"{W}rPr/{W}b")
        if b is None and not style_bold:
            return False
        if b is not None and b.get(W + "val") in ("0", "false"):
            return False
    return True


def all_italic(p) -> bool:
    """Every run with text set in italic by direct formatting (GffTchad's subsection headings)."""
    runs = [r for r in p.iter(W + "r") if clean("".join(t.text or "" for t in r.iter(W + "t")))]
    return bool(runs) and all(
        r.find(f"{W}rPr/{W}i") is not None
        and r.find(f"{W}rPr/{W}i").get(W + "val") not in ("0", "false")
        for r in runs
    )


def note_docx(path: Path, doc: Doc) -> dict:
    z = zipfile.ZipFile(path)
    names = z.namelist()
    styles = docx_styles(z)
    body = etree.fromstring(z.read("word/document.xml")).find(W + "body")
    has_outline = False
    candidates = []
    title_para = None
    list_items = 0

    def walk(el) -> None:
        nonlocal has_outline, title_para, list_items
        for child in el:
            if child.tag == W + "p":
                sid_el = child.find(f"{W}pPr/{W}pStyle")
                sid = sid_el.get(W + "val") if sid_el is not None else None
                name, ol, sbold = styles.get(sid, (sid or "", None, False))
                direct = child.find(f"{W}pPr/{W}outlineLvl")
                if direct is not None:
                    ol = int(direct.get(W + "val"))
                text = clean(w_text(child))
                if not text:
                    continue
                lname = (name or "").lower()
                if lname.startswith("toc"):
                    if re.search(r"[A-Za-z]{3}", text):  # not a bare page number
                        doc.furnish("table of contents", text[:60])
                    continue
                if lname == "title":
                    title_para = title_para or text
                    doc.heading(0, text)
                    continue
                if ol is not None and ol < 9:
                    has_outline = True
                    doc.heading(ol + 1, text)
                    continue
                m = HEADING_NAME.search(name or "")
                if m:
                    has_outline = True
                    doc.heading(int(m.group(1)), text, source=f"style name {name}")
                    continue
                if child.find(f"{W}pPr/{W}numPr") is not None:
                    list_items += 1
                bold = all_bold(child, sbold)
                if len(text.split()) <= 14 and not text.endswith((".", ",", ";", ":")) and bold:
                    candidates.append(text)
                doc.styled_para(text, bold, all_italic(child))
            elif child.tag == W + "tbl":
                rows = child.findall(W + "tr")
                cols = max(
                    (
                        sum(
                            int(tc.find(f"{W}tcPr/{W}gridSpan").get(W + "val"))
                            if tc.find(f"{W}tcPr/{W}gridSpan") is not None
                            else 1
                            for tc in r.findall(W + "tc")
                        )
                        for r in rows
                    ),
                    default=0,
                )
                first = next(
                    (
                        clean(w_text(tc))
                        for r in rows
                        for tc in r.findall(W + "tc")
                        if clean(w_text(tc))
                    ),
                    "",
                )
                if len(rows) < 2 or cols < 2:
                    # a one-cell box or a one-column frame (10 Rules' callouts): layout, its text body
                    doc.extras["layout_tables"] = doc.extras.get("layout_tables", 0) + 1
                    for tc in (tc for r in rows for tc in r.findall(W + "tc")):
                        walk(tc)
                else:
                    doc.table(len(rows), cols, first)
            elif child.tag in (W + "sdt", W + "customXml", W + "sdtContent"):
                walk(child)

    walk(body)
    for sdt in body.iter(W + "sdtContent"):
        pass  # walked above through W:sdt
    doc.lists = {"lists": None, "items": list_items}
    if len(doc.headings) < 5:
        doc.flags.append(
            "fewer than 5 styled headings: bold short lines listed as candidates, to judge by hand"
        )
        doc.extras["heading_candidates"] = candidates[:80]
    for part, kind in (("word/footnotes.xml", "footnote"), ("word/endnotes.xml", "endnote")):
        if part in names:
            for n in etree.fromstring(z.read(part)).iter(W + kind):
                if n.get(W + "type") is None:
                    doc.notes[kind].append(clean(w_text(n))[:80])
    btext = body_text_of(doc)
    for n in sorted(x for x in names if re.match(r"word/(header|footer)\d*\.xml$", x)):
        kind = "running header" if "header" in n else "running footer"
        t = clean(w_text(etree.fromstring(z.read(n))))
        if t and not t.isdigit():
            for s in distinct_strings(t, btext) or [t[:60]]:
                doc.furnish(kind, s)
    # Word stores each text box twice (mc:Choice and a VML mc:Fallback): count the Choice copy
    boxes = [
        clean("".join(t.text or "" for t in b.iter(W + "t")))
        for b in body.iter(W + "txbxContent")
        if not any(etree.QName(a).localname == "Fallback" for a in b.iterancestors())
    ]
    doc.extras["text_boxes"] = [b[:80] for b in boxes if b]
    if "word/comments.xml" in names:
        doc.extras["comments"] = [
            clean(w_text(c))[:80]
            for c in etree.fromstring(z.read("word/comments.xml")).iter(W + "comment")
        ]
    doc.extras["tracked_insertions"] = len(list(body.iter(W + "ins")))
    doc.extras["tracked_deletions"] = len(list(body.iter(W + "del")))
    meta = ""
    if "docProps/core.xml" in names:
        meta = clean(
            " ".join(
                etree.fromstring(z.read("docProps/core.xml")).xpath(
                    "//*[local-name()='title']/text()"
                )
            )
        )
    return {"title_metadata": meta, "title_paragraph": title_para}


# ---------------------------------------------------------------- ODT (raw OpenDocument)

NS = {
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
}
T, TB, O, ST, D, FO = (f"{{{NS[k]}}}" for k in ("text", "table", "office", "style", "draw", "fo"))


def odf_text(el) -> str:
    """Text of an element, without notes' bodies, comments or deleted text; spaces and tabs kept."""
    out = []

    def rec(e):
        if e.tag in (T + "note", O + "annotation", T + "tracked-changes", D + "frame"):
            if e.tag == T + "note":
                cit = e.find(T + "note-citation")
                out.append(cit.text or "" if cit is not None else "")
            out.append(e.tail or "")
            return
        if e.tag == T + "s":
            out.append(" " * int(e.get(T + "c", "1")))
        elif e.tag in (T + "tab", T + "line-break"):
            out.append(" ")
        else:
            out.append(e.text or "")
        for c in e:
            rec(c)
        if e is not el:
            out.append(e.tail or "")

    rec(el)
    return "".join(out)


def odt_styles(z: zipfile.ZipFile) -> dict:
    """paragraph style name -> (display name, outline level or None, bold), through parent styles."""
    raw = {}
    for part in ("styles.xml", "content.xml"):
        x = etree.fromstring(z.read(part))
        for s in x.iter(ST + "style"):
            if s.get(ST + "family") != "paragraph":
                continue
            tp = s.find(ST + "text-properties")
            bold = (
                None
                if tp is None or tp.get(FO + "font-weight") is None
                else tp.get(FO + "font-weight") in ("bold", "700", "800", "900")
            )
            lvl = s.get(ST + "default-outline-level")
            raw[s.get(ST + "name")] = (
                s.get(ST + "display-name") or s.get(ST + "name"),
                int(lvl) if lvl else None,
                s.get(ST + "parent-style-name"),
                bold,
            )
    out = {}
    for n in raw:
        disp, lvl, parent, bold = raw[n]
        seen = set()
        cur = parent
        names = [disp]
        while cur in raw and cur not in seen:
            seen.add(cur)
            d2, l2, p2, b2 = raw[cur]
            names.append(d2)
            lvl = lvl if lvl is not None else l2
            bold = bold if bold is not None else b2
            cur = p2
        out[n] = (names, lvl, bool(bold))
    return out


def odt_span_bold(z: zipfile.ZipFile) -> dict:
    """text style name -> True (bold) / False (explicitly not bold)."""
    out = {}
    for part in ("styles.xml", "content.xml"):
        for s in etree.fromstring(z.read(part)).iter(ST + "style"):
            if s.get(ST + "family") != "text":
                continue
            tp = s.find(ST + "text-properties")
            if tp is not None and tp.get(FO + "font-weight"):
                out[s.get(ST + "name")] = tp.get(FO + "font-weight") in (
                    "bold",
                    "600",
                    "700",
                    "800",
                    "900",
                )
    return out


def odt_bold_share(p, para_bold: bool, span_bold: dict) -> float:
    """Share of a paragraph's characters set in bold, by paragraph style and span styles."""
    bold = total = 0

    def rec(e, b: bool) -> None:
        nonlocal bold, total
        if e.tag in (T + "note", O + "annotation"):
            return
        if e.tag == T + "span":
            b = span_bold.get(e.get(T + "style-name"), b)
        n = len((e.text or "").strip())
        total += n
        bold += n if b else 0
        for c in e:
            rec(c, b)
            m = len((c.tail or "").strip())
            total += m
            bold += m if b else 0

    rec(p, para_bold)
    return bold / total if total else 0.0


def note_odt(path: Path, doc: Doc) -> dict:
    z = zipfile.ZipFile(path)
    styles = odt_styles(z)
    span_bold = odt_span_bold(z)
    content = etree.fromstring(z.read("content.xml"))
    office_text = content.find(f"{O}body/{O}text")
    title_para = None
    candidates = []
    has_outline = False
    items = 0

    def walk(el) -> None:
        nonlocal title_para, has_outline, items
        for child in el:
            if child.tag == T + "h":
                has_outline = True
                doc.heading(int(child.get(T + "outline-level", "1")), odf_text(child))
            elif child.tag == T + "p":
                names, lvl, sbold = styles.get(
                    child.get(T + "style-name"), ([child.get(T + "style-name") or ""], None, False)
                )
                text = clean(odf_text(child))
                if not text:
                    continue
                lnames = [n.lower() for n in names if n]
                if any(n.startswith(("contents", "toc", "table of contents")) for n in lnames):
                    doc.furnish("table of contents", text[:60])
                elif "title" in lnames:
                    title_para = title_para or text
                    doc.heading(0, text, source="title style")
                elif lvl is not None:
                    has_outline = True
                    doc.heading(lvl, text, source="outline level of a paragraph style")
                elif any(HEADING_NAME.search(n) for n in names if n):
                    # "Heading 1" with no outline level (Cost and Price), like Cochrane's DOCX
                    has_outline = True
                    lv = next(
                        int(HEADING_NAME.search(n).group(1))
                        for n in names
                        if n and HEADING_NAME.search(n)
                    )
                    doc.heading(
                        lv, text, source=f"style name {names[-1] if len(names) == 1 else names[0]}"
                    )
                else:
                    bold = odt_bold_share(child, sbold, span_bold) >= 0.9
                    if (
                        len(text.split()) <= 14
                        and not text.endswith((".", ",", ";", ":"))
                        and bold
                    ):
                        candidates.append(text)
                    doc.styled_para(text, bold, False)
            elif child.tag == T + "list":
                doc.lists["lists"] += 1
                for li in child.iter(T + "list-item"):
                    items += 1
                # numbered sections often sit in a list (HardwareX's WWNum8): a text:h there is a
                # heading, and a paragraph goes through the hand note's explicit promotes
                for el in child.iter(T + "h", T + "p"):
                    if el.tag == T + "h":
                        has_outline = True
                        doc.heading(
                            int(el.get(T + "outline-level", "1")),
                            odf_text(el),
                            source="text:h in a list",
                        )
                    else:
                        doc.styled_para(odf_text(el), False, False)
            elif child.tag == TB + "table":
                rows = list(child.iter(TB + "table-row"))
                cols = max(
                    (
                        sum(
                            int(c.get(TB + "number-columns-repeated", "1"))
                            if not clean(odf_text(c))
                            else int(c.get(TB + "number-columns-spanned", "1"))
                            for c in r
                            if c.tag in (TB + "table-cell", TB + "covered-table-cell")
                        )
                        for r in rows
                    ),
                    default=0,
                )
                first = next(
                    (
                        clean(odf_text(c))
                        for r in rows
                        for c in r
                        if c.tag == TB + "table-cell" and clean(odf_text(c))
                    ),
                    "",
                )
                if len(rows) < 2 or cols < 2:
                    # a one-cell box (Kenya's quotes, d2.1's code listings): layout, its text body
                    doc.extras["layout_tables"] = doc.extras.get("layout_tables", 0) + 1
                    for cell in (c for r in rows for c in r if c.tag == TB + "table-cell"):
                        walk(cell)
                else:
                    doc.table(len(rows), min(cols, 200), first)
            elif child.tag in (T + "section", T + "table-of-content", T + "index-body"):
                if child.tag == T + "table-of-content":
                    for p in child.iter(T + "p"):
                        doc.furnish("table of contents", clean(odf_text(p))[:60])
                    continue
                walk(child)

    walk(office_text)
    doc.lists["items"] = items
    if len(doc.headings) < 5:
        doc.flags.append(
            "fewer than 5 marked headings: bold short lines listed as candidates, to judge by hand"
        )
        doc.extras["heading_candidates"] = candidates[:80]
    for n in content.iter(T + "note"):
        kind = n.get(T + "note-class", "footnote")
        body = n.find(T + "note-body")
        doc.notes.setdefault(kind, []).append(
            clean(odf_text(body))[:80] if body is not None else ""
        )
    doc.extras["comments"] = [
        clean(" ".join(p.xpath(".//text()", namespaces=NS)))[:80]
        for p in content.iter(O + "annotation")
    ]
    doc.extras["tracked_changes"] = len(list(content.iter(T + "changed-region")))
    doc.extras["text_boxes"] = [
        clean(odf_text(b))[:80] for b in content.iter(D + "text-box") if clean(odf_text(b))
    ]
    btext = body_text_of(doc)
    st = etree.fromstring(z.read("styles.xml"))
    for tag, kind in ((ST + "header", "running header"), (ST + "footer", "running footer")):
        for e in st.iter(tag):
            t = clean(odf_text(e))
            if t and not t.isdigit():
                for s in distinct_strings(t, btext) or [t[:60]]:
                    doc.furnish(kind, s)
    meta = clean(
        " ".join(etree.fromstring(z.read("meta.xml")).xpath("//*[local-name()='title']/text()"))
    )
    return {"title_metadata": meta, "title_paragraph": title_para}


# ---------------------------------------------------------------- driver

READERS = {"html": note_html, "epub": note_epub, "docx": note_docx, "odt": note_odt}


def main() -> None:
    """Draft every note from the markup, then apply notes/hand.yaml (the hand judgements: what
    was checked, which lines are headings, which styled headings are not). A note is always
    regenerated; the hand judgements live only in hand.yaml, so they survive a redraft."""
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure.text_formats_notes")
    p.add_argument("files", nargs="*", help="only these file names")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding formats/")
    p.add_argument("--out", metavar="DIR", help="write every note under DIR instead")
    args = p.parse_args()
    only = set(args.files)
    corpus = corpus_root(args.corpus)
    root = corpus / "formats"
    manifest = yaml.safe_load((MANIFESTS / "text-formats.yaml").read_text(encoding="utf-8"))
    licence = {f["file"]: f.get("licence") for f in manifest["files"]}
    hand_all = (
        yaml.safe_load((NOTES / "hand.yaml").read_text(encoding="utf-8"))
        if (NOTES / "hand.yaml").exists()
        else {}
    )
    hand_all = hand_all or {}
    unused = set(hand_all)
    for fmt, fn in READERS.items():
        for path in sorted((root / fmt).iterdir()):
            if only and path.name not in only:
                continue
            key = f"{fmt}/{path.name}"
            if args.out:
                base = Path(args.out)
            elif licence.get(key) in COMMITTABLE_LICENCES:
                base = NOTES
            else:
                base = local_truth(corpus) / "text-formats"
            out = base / fmt / (path.name + ".yaml")
            hand = hand_all.get(key) or {}
            unused.discard(key)
            doc = Doc(hand)
            head = fn(path, doc)
            note = {
                "file": key,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "drafted": "formats_notes.py from the raw markup (lxml); none of the app's readers",
                "hand_edited": bool(hand),
                "checked": hand.get("checked", []),
                **({"remarks": hand["remarks"]} if hand.get("remarks") else {}),
                **{k: v for k, v in head.items() if v},
                **hand.get("set", {}),
                "headings": doc.headings,
                "sections": doc.sections_out(),
                "tables": doc.tables,
                "notes": {
                    k: {"count": len(v), "samples": v[:5]} for k, v in doc.notes.items() if v
                },
                "references": {"count": len(doc.references), "samples": doc.references[:3]}
                if doc.references
                else None,
                "lists": doc.lists,
                "furniture": doc.furniture,
                "extras": doc.extras,
                "flags": doc.flags,
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                yaml.safe_dump(note, sort_keys=False, allow_unicode=True, width=110),
                encoding="utf-8",
            )
            secs = note["sections"]
            print(
                f"draft {fmt:4} {path.name[:52]:52} h={len(doc.headings):4} sec={len(secs):4} "
                f"with_first={sum('first' in s for s in secs):4} tab={len(doc.tables):3} "
                f"notes={sum(len(v) for v in doc.notes.values()):4} furn={len(doc.furniture):3} flags={len(doc.flags)}"
                f"{' hand' if hand else ''}"
            )
    if unused and not only:
        print("hand.yaml entries naming no file:", sorted(unused))


if __name__ == "__main__":
    main()
