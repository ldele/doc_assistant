"""Record what the table finder reads from one PDF page, as JSON (ADR-071, idea 5).

The finder (`doc_assistant.ingest.table_rules`) reads a page through five calls: its words, its
text, its drawings, its image boxes and its size. This records exactly those, so a page can be
replayed in a test without its PDF (no fonts, no images, a few kilobytes) by
:class:`ReplayPage`. The cell truth for each page is written by hand in ``grids.json``.

Run from the repository root, once per fixture page::

    uv run --no-sync python tests/fixtures/tables/capture.py <pdf> <page> <out.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def capture(pdf: str, page_number: int) -> dict[str, Any]:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        page = doc[page_number - 1]
        drawings = []
        for d in page.get_drawings():
            items = []
            for it in d["items"]:
                if it[0] in ("l", "c"):
                    items.append([it[0], *[[round(p.x, 2), round(p.y, 2)] for p in it[1:]]])
                elif it[0] == "re":
                    r = it[1]
                    items.append(
                        ["re", [round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)]]
                    )
                elif it[0] == "qu":
                    q = it[1]
                    items.append(
                        ["qu", [[round(p.x, 2), round(p.y, 2)] for p in (q.ul, q.ur, q.ll, q.lr)]]
                    )
            r = d["rect"]
            drawings.append(
                {"rect": [round(v, 2) for v in (r.x0, r.y0, r.x1, r.y1)], "items": items}
            )
        return {
            "size": [round(page.rect.width, 2), round(page.rect.height, 2)],
            "text": page.get_text(),
            "words": [
                [round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2), w[4]]
                for w in page.get_text("words")
            ],
            "drawings": drawings,
            "images": [[round(v, 2) for v in i["bbox"]] for i in page.get_image_info()],
        }


class ReplayPage:
    """A page that answers the finder's five calls from a capture."""

    def __init__(self, data: dict[str, Any]) -> None:
        import pymupdf

        self._data = data
        self.rect = pymupdf.Rect(0, 0, *data["size"])

    def get_text(self, kind: str = "text") -> Any:
        if kind == "words":
            return [(*w, 0, 0, i) for i, w in enumerate(self._data["words"])]
        return self._data["text"]

    def get_drawings(self) -> list[dict[str, Any]]:
        import pymupdf

        out = []
        for d in self._data["drawings"]:
            items: list[tuple[Any, ...]] = []
            for it in d["items"]:
                if it[0] in ("l", "c"):
                    items.append((it[0], *[pymupdf.Point(*p) for p in it[1:]]))
                elif it[0] == "re":
                    items.append(("re", pymupdf.Rect(*it[1]), 1))
                elif it[0] == "qu":
                    items.append(("qu", pymupdf.Quad(*[pymupdf.Point(*p) for p in it[1]])))
            out.append({"rect": pymupdf.Rect(*d["rect"]), "items": items})
        return out

    def get_image_info(self) -> list[dict[str, Any]]:
        return [{"bbox": tuple(b)} for b in self._data["images"]]


if __name__ == "__main__":
    pdf, number, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    text = json.dumps(capture(pdf, number), ensure_ascii=False)
    out.write_text(text + chr(10), encoding="utf-8")  # end-of-file-fixer wants the newline
    print(out, out.stat().st_size // 1024, "KB")
