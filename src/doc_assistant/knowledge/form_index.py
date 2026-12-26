"""Which of many surface forms can occur in a text, found from the text's own words.

Presence, the written forms, the definition scan and the epistemics projection each ask, of every
passage, which of the vocabulary's forms it mentions. Trying every form on every passage costs the
library times the vocabulary: on a made-up library of 100 documents with 400 terms, most of a graph
rebuild. A passage holds a few hundred words, so the question is turned round here: a form is filed
under one of its words, and a passage is asked only about the forms filed under words it holds.

**It never decides a match.** :meth:`FormIndex.candidates` names every form that could match, and
some that do not; the caller's matcher still judges each. Why it cannot miss one:

* a matcher finds a form only as a whole word (``concept_skeleton.compile_boundary_pattern``), and
  what may join two words of a form is whitespace or a dash. So every unbroken run of ``a-z0-9`` in
  the form is an unbroken run of the casefolded text wherever the form matches;
* that breaks only for the few characters outside ASCII that case folding turns into an ASCII
  letter, or that a case-blind pattern takes for one (:data:`ODD_CHARACTERS`). A text or a form
  that holds one is not filed: every form is a candidate for such a text, and such a form is a
  candidate for every text.

Pure, and imports nothing of the knowledge layer.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

#: Every character outside ASCII whose casefold holds an ASCII letter or digit, or that a
#: case-blind pattern matches to one: sharp s, dotted and dotless i, the long s, the Kelvin sign,
#: five letters that fold to a letter and a mark, and the Latin ligatures. By code point, so the
#: source says which. A unit test derives the same set from Python itself.
ODD_CHARACTERS = frozenset(
    chr(code)
    for code in (
        *(0x00DF, 0x0130, 0x0131, 0x0149, 0x017F, 0x01F0),
        *(0x1E96, 0x1E97, 0x1E98, 0x1E99, 0x1E9A, 0x1E9E, 0x212A),
        *range(0xFB00, 0xFB07),
    )
)
_ODD = re.compile("[" + "".join(sorted(ODD_CHARACTERS)) + "]")
_RUN = re.compile(r"[a-z0-9]+")


def _is_odd(text: str) -> bool:
    return not text.isascii() and _ODD.search(text) is not None


class FormIndex:
    """The casefolded ``forms`` of a vocabulary, filed by word. A form is known by its position.

    ``None`` stands for a form that cannot be filed because its matcher finds more than the form
    itself (a plural, extraction damage): it is a candidate for every text."""

    def __init__(self, forms: Sequence[str | None]) -> None:
        self._size = len(forms)
        self._always: list[int] = []
        self._by_run: dict[str, list[tuple[int, frozenset[str]]]] = {}
        for position, form in enumerate(forms):
            runs = frozenset(_RUN.findall(form)) if form and not _is_odd(form) else frozenset()
            if not runs:
                self._always.append(position)
                continue
            # Under its longest word, which the fewest texts hold.
            key = max(sorted(runs), key=len)
            self._by_run.setdefault(key, []).append((position, runs))

    def candidates(self, text: str, low: str) -> Sequence[int]:
        """The positions of the forms ``text`` may mention, in order. ``low`` is its casefold."""
        if not self._by_run:
            return self._always
        if _is_odd(text):
            return range(self._size)
        words = set(_RUN.findall(low))
        found = [
            position
            for word in words & self._by_run.keys()
            for position, runs in self._by_run[word]
            if runs <= words
        ]
        if self._always:
            found.extend(self._always)
        found.sort()
        return found
