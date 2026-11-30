# Table finder fixtures (ADR-071)

Fifteen pages that hold a table, each recorded as what the table finder
(`src/doc_assistant/ingest/table_rules.py`) reads from it: the page's words, text, drawn strokes,
image boxes and size (`pages/<id>.json`, written by `capture.py`). No PDF, font or image is kept.
`grids.json` holds each page's table as a reader sees it, written by hand from the rendered page,
and the number of body cells the finder placed in the right column when it was built
(`cells_placed_at_least`). `tests/unit/ingest/test_table_fixtures.py` fails when a change places
fewer, the way a locked setting fails an experiment that does worse.

None of these papers was used to write the finder's rules; they were its two unseen test sets.

## Sources and licence

Every page comes from an open-access article published under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/). The
fixture is a derived record of one page (its words and the positions of its lines), changed from
the original by leaving out everything else. The authors are credited by each article's own record:

| Fixture | Journal | Article |
|---|---|---|
| U01 | PLOS ONE | <https://doi.org/10.1371/journal.pone.0359542>, p. 9 |
| U03 | PLOS ONE | <https://doi.org/10.1371/journal.pone.0357768>, p. 4 |
| U05 | eLife | <https://doi.org/10.7554/eLife.105146>, p. 28 |
| U07 | BMC Public Health | <https://doi.org/10.1186/s12889-026-29675-1>, p. 7 |
| U08 | BMC Public Health | <https://doi.org/10.1186/s12889-026-29630-0>, p. 7 |
| U09 | BMC Public Health | <https://doi.org/10.1186/s12889-026-29728-5>, p. 8 |
| U10 | arXiv | <https://arxiv.org/abs/2609.38503>, p. 106 |
| U11 | arXiv | <https://arxiv.org/abs/2609.40156>, p. 39 |
| U12 | arXiv | <https://arxiv.org/abs/2610.00322>, p. 4 |
| V01 | Scientific Reports | <https://doi.org/10.1038/s41598-026-75061-7>, p. 3 |
| V03 | Scientific Reports | <https://doi.org/10.1038/s41598-026-72569-w>, p. 3 |
| V04 | Frontiers in Psychology | <https://doi.org/10.3389/fpsyg.2026.2008072>, p. 5 |
| V06 | Frontiers in Psychology | <https://doi.org/10.3389/fpsyg.2026.1910559>, p. 5 |
| V11 | arXiv | <https://arxiv.org/abs/2610.40685>, p. 9 |
| V12 | arXiv | <https://arxiv.org/abs/2610.40766>, p. 4 |

The truth was written by the agent that built the finder and has not been checked by a person.
