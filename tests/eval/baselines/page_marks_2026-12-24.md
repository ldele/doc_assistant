<!-- status: active · updated: 2026-12-24 (ROADMAP 24: the cited passage marked on the picture of its page) · class: baseline -->

# Marking a cited passage on its page: right, wrong or declined (ROADMAP 24)

**On the 14 papers kept for the test, 851 of 882 marks are right, 22 are right but loose, 6 are
declined and 3 are counted wrong (0.3 %, 95 % interval 0.1 to 1.0 %).** Read by eye, the 3 are in
the right place: the program that checks reads those letters differently. On 40 page pictures looked
at one by one, no mark is in the wrong place.

**What it does not say:** these are 28 machine-learning papers with a text layer. Nothing here
measures scans, right-to-left text, or books.

## Method

- **Under test:** `library/page_marks.py`. It looks for the passage's own letters among the page's
  words, marks what it finds, and declines when less than 60 % is found. Between 60 % and 90 % it
  says that only part is marked.
- **Papers:** the 28 of `tests/eval/public_corpus.manifest.json`, their text freshly extracted with
  the current reader. Names in order, every other paper: 14 to tune on, 14 to test on.
- **Unit:** a passage's text on one page. A passage over a page break gives two. All kinds: body,
  table, caption, reference list; one and two columns.
- **The judge shares nothing with the code under test.** Another PDF program (pdfium) reads the
  characters whose middle lies in a marked area. *Own*: the share of the passage's words found there.
  *Held*: the share of the words found there that are the passage's. **Right:** own at least 90 %,
  and held at least 80 % (or the app said *part*). **Wrong:** own under 80 %, or held under 60 % when
  the app claimed all of it. Between them: **loose**.
- **By eye:** 40 pictures drawn from both halves with a fixed seed: 16 body, 8 captions, 7 reference
  lists, 9 tables.
- **Order of work:** every threshold was set on the tuning half, then the test half was run. It
  showed two passages that were a lone page number; dropping such a number is the only change made
  after it, and the numbers below are of the second run. Before that change the test half read
  851 right, 22 loose, 3 wrong and 8 declined, of 884.
- **Cost:** $0. No model.

## 1 · Results

| | Right | Loose | Wrong | Declined | All |
|---|---:|---:|---:|---:|---:|
| **Test half** | **851** | **22** | **3** | **6** | **882** |
| — body | 638 | 20 | 3 | 6 | 667 |
| — captions | 98 | 0 | 0 | 0 | 98 |
| — reference lists | 62 | 1 | 0 | 0 | 63 |
| — tables | 53 | 1 | 0 | 0 | 54 |
| Tuning half | 749 | 10 | 1 | 0 | 760 |
| By eye (40, both halves) | 40 | — | 0 | — | 40 |

Said to be marked in part: 16 in the test half, 14 in the tuning half.

**The four counted wrong.** Three are footnotes of web addresses in the ColBERT paper, whose joined
letters pdfium reads as other characters; one is a table of formulas in the scaling-laws paper,
whose small letters it reads in another order. All four marks are where the passage is.

**The six declined** are tables without rules that the table finder does not draw, and whose stored
text is in another order than the page prints it. Declining is what is wanted there.

## 2 · In the app

378 passages of the 28 papers asked for through the route, every third one: 100 (26 %) run over a
page break and have a mark on each page. 354 are marked whole on every page, 19 in part on one, and
5 have a page where the place could not be found.

## 3 · Speed

| | Median | 95th percentile | Longest |
|---|---:|---:|---:|
| One passage, the file opened each time (test half) | 9 ms | 26 ms | 200 ms |
| The route, in the running app (378 passages) | 24 ms | 45 ms | 376 ms |

From the press on *Show the page* to the mark: 109 ms in chat; 43 to 149 ms from a document's own
passages. The page picture comes first and does not wait for the mark.

## 4 · What a mark leaves out

- A display formula is often not in the stored passage. It is then not marked, and the areas above
  and below it are. The mark shows what the passage holds, not a tidy block.
- A table with two-line cells and no rules is marked in several small areas.
- A chart cited as a figure is marked by the box its detection kept. A figure known only by its
  caption has no box and is said to be not found.

## Not measured

- Pages turned on their side: one drawn page in the tests, none in the 28 papers.
- Word boxes are up to 0.5 % of the page taller or shorter once the table reader is loaded: on 283
  marks, the same ones were found and declined, and one changed the column it names.
