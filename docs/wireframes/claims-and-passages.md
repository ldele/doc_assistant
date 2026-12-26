<!-- status: active · updated: 2026-12-24 (revision 1 drawn, waiting for the owner's markup) · class: living -->

# Wireframe: claims to check, and passages opened at their place (ROADMAP 115 and 116)

The scene is `claims-and-passages.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/claims-and-passages.excalidraw`, mark it up, and export it
back over the same file. Nothing is built.

**Revision 1, 2026-12-24.** Five screens, with one real answer of a small local model:

1. **Two sentences to check, both closed** (`[s1]`)
2. **A weakly grounded sentence, its passage beside it** (`[s2]`)
3. **The document in the Library, at the passage** (`[s3]`)
4. **An uncited sentence: nearest passages, not support** (`[s4]`)
5. **A past chat: the passage found again, or not** (`[s5]`)

## Why suggestions must never read as support

The question was *How does dense passage retrieval compare with BM25?* The model began its answer
with *BM25 performs better than BM25 when k is small*, and named no source. The nearest passage in
the library, scored 0.998 out of 1 by the reranker, says *DPR performs consistently better than BM25
on all datasets*. The closest passage is the one that shows the sentence is wrong. Offered as
support, it would have lent the error a source.

The other flagged sentence is the reverse. It is marked *weakly grounded* because its passage ranked
last of ten for the question, at 0.12. The passage holds the sentence almost word for word. One look
settles it, which is what this drawing is for.

## Can each passage be placed in its document?

Counted on the 28 public papers of the test library: 497 pages, 1,236 passages.

| Situation | Passages without a place | Why |
|---|---|---|
| A library indexed where it stands | 0 of 1,236 | Each has its position and page, and the text there equals the passage |
| The search pieces inside them | 3 of 6,850 pieces | Labels read off a figure, changed while cutting. Their passages are still placed, so the reader loses nothing |
| A library copied or moved to another folder | **1,236 of 1,236** | Each passage keeps the full path of its text file in the old folder. The app rightly refuses files outside the open library, then blames the indexing |
| A past chat | **all** | The answer's record does not keep the passage's place |

The third row is a fault and can be mended without indexing again: the app already knows how to find
its own copy of a text file (`ingest/cache.py`, `locate_cache`), and these two controls do not ask
it. After the change it must check that the text at the position is the passage.

Two more counts shape the drawing:

- **1,030 of 1,236 passages are longer than the 800 characters the panel shows**, and nothing says
  there is more.
- **504 (41%) run on to a later page.** The document opens at the first.

**Marking the passage on the picture of the page.** The words of a passage were matched with the
words the PDF holds, for the 1,228 passages that have words:

| Words found on the page | Passages |
|---|---|
| 90% or more | 1,036 (84%) |
| 70 to 90% | 150 (12%) |
| Less | 42 (3%), mostly tables, figure labels and passages of one to three words |

The matching takes about a thousandth of a second, 0.18 s at worst. Only PDFs were in the test
library; the other file types have no page picture.

## What a past chat lacks

An answer's record keeps, for each passage, the document and its first 400 characters. It leaves out
the passage's place and full text, on purpose, to stay small. So *In context* and *Show the page*
cannot be offered.

Those two facts are enough to find the passage again: 272 of the 273 passages kept by 27 recorded
answers were found in their document from their opening words, none in two places, and one was not
found. Three changes give a past chat the same controls:

1. New answers also keep the passage's place, a short key.
2. An older one is looked up by document and opening words when it is opened.
3. When neither finds it, the card says so and shows what was kept (`[s5-gone]`).

## What the drawing decides

- **One line for each sentence, one open at a time** (`[s1-row-a4]`, `[s2-row-a4]`), in the order of
  the answer. The heading counts *sentences to check*. A decided line stays, greyed, with its
  decision.
- **The open sentence is outlined in the answer** and scrolled into view (`[s2-a4]`).
- **Its passage opens beside it** in the column the sources use today (`[s2-col]`), whole, scrolled to
  the words it shares with the sentence. The tint means *the same words*, not *supports*
  (`[s2-pm]`). On a narrow window it opens under the line.
- **The reason is one sentence**, and says what the mark does not mean (`[s2-why-a4]`).
- **An uncited sentence gets at most three nearest passages**, under a standing line that the answer
  did not cite them and that they may say the opposite (`[s4-note]`). No tint, no score. They never
  change the answer, its citations or its marks.
- **One press opens the document at the passage** (`[s2-pshow]`), marked on the page (`[s3-mark]`)
  when at least seven words in ten are found there. Otherwise the page opens without a mark and
  says so. *Back to the answer* returns (`[s3-back]`).
- **A past chat works the same** (`[s5]`).

To decide with the drawing: the uncited sentence's suggestions, shown at once or on a press; whether
the row's three words stay *Accept*, *Reject* and *Edit*; and whether the page mark comes with the
first build or after it.

## Found while drawing

The answer's first flagged sentence is half a sentence. The splitter cuts at *vs.*, so the half
before it is called *uncited* although the full sentence names its source. In the 27 recorded answers
that happened once among 12 uncited sentences: a small fault, and a false alarm each time.

## Wireframe

Reading: `screens 5 · components 192 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`; the
lint has no finding. The grey `-why` notes are the reviewer's, never built.

```text
## Wireframe reading
5 screens, 192 components, 2 connections, 0 annotations.
Approved: 0 of 5 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 — Two sentences to check, both closed"  [s1] frame 1280x820 · not approved yet
  1. header  [s1-hdr] rectangle 1280x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 90x28 · fill #4a3fa6
    1.2. button "Library"  [s1-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s1-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s1-rail] rectangle 200x780 · fill #f8f7f3
    2.1. button "New chat"  [s1-new] rectangle 176x30 · fill #ffffff
    2.2. list-item "How does dense passage ..."  [s1-c0] rectangle 176x34 · fill #efece5
    2.3. list-item "What is a Neural Turing ..."  [s1-c1] rectangle 176x34 · fill #f8f7f3
    2.4. list-item "How does ColBERT score ..."  [s1-c2] rectangle 176x34 · fill #f8f7f3
  3. text "How does dense passage retrieval compare with B…"  [s1-q] rectangle 430x34 · fill #efece5
  4. text "BM25 performs better than BM25 when k is small …"  [s1-a0] rectangle 760x25 · fill #ffffff
  5. text "59.1% for top-20 accuracy on Natural Questions)…"  [s1-a1] rectangle 760x25 · fill #ffffff
  6. text "Our dense retriever outperforms a strong Lucene…"  [s1-a2] rectangle 760x42 · fill #ffffff
  7. text "The gap is especially large when k is small [3]."  [s1-a3] rectangle 760x25 · fill #ffffff
  8. text "We find that using a similar configuration (7 g…"  [s1-a4] rectangle 760x42 · fill #fbeecb
  9. text "2 sentences to check"  [s1-rh] text 760x18 · 14px
  10. card  [s1-row-a0] rectangle 760x36 · fill #ffffff
    10.1. button ">"  [s1-open-a0] rectangle 26x26 · fill #ffffff
    10.2. text "uncited"  [s1-bad-a0] rectangle 112x22 · fill #f7dcd6
    10.3. text "BM25 performs better than BM25 when k is ..."  [s1-txt-a0] text 510x15 · 12px
    10.4. text "to check"  [s1-dec-a0] text 70x14 · 11px
  11. card  [s1-row-a4] rectangle 760x36 · fill #ffffff
    11.1. button ">"  [s1-open-a4] rectangle 26x26 · fill #ffffff
    11.2. text "weakly grounded"  [s1-bad-a4] rectangle 112x22 · fill #fbeecb
    11.3. text "We find that using a similar configuration ..."  [s1-txt-a4] text 510x15 · 12px
    11.4. text "to check"  [s1-dec-a4] text 70x14 · 11px
  12. text "Reviewer: this is a real answer of a small loca…"  [s1-n1] text 760x60 · 12px
  13. input "Ask a question"  [s1-ask] rectangle 650x46 · fill #ffffff
  14. button "Send"  [s1-send] rectangle 100x46 · fill #4a3fa6

### Screen 2 "S2 — A weakly grounded sentence, its passage be…"  [s2] frame 1280x820 · not approved yet
  1. header  [s2-hdr] rectangle 1280x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 90x28 · fill #4a3fa6
    1.2. button "Library"  [s2-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s2-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s2-rail] rectangle 200x780 · fill #f8f7f3
    2.1. button "New chat"  [s2-new] rectangle 176x30 · fill #ffffff
    2.2. list-item "How does dense passage ..."  [s2-c0] rectangle 176x34 · fill #efece5
    2.3. list-item "What is a Neural Turing ..."  [s2-c1] rectangle 176x34 · fill #f8f7f3
    2.4. list-item "How does ColBERT score ..."  [s2-c2] rectangle 176x34 · fill #f8f7f3
  3. text "How does dense passage retrieval compare with B…"  [s2-q] rectangle 430x34 · fill #efece5
  4. text "BM25 performs better than BM25 when k is small …"  [s2-a0] rectangle 600x25 · fill #ffffff
  5. text "59.1% for top-20 accuracy on Natural Questions)…"  [s2-a1] rectangle 600x25 · fill #ffffff
  6. text "Our dense retriever outperforms a strong Lucene…"  [s2-a2] rectangle 600x42 · fill #ffffff
  7. text "The gap is especially large when k is small [3]."  [s2-a3] rectangle 600x25 · fill #ffffff
  8. text "We find that using a similar configuration (7 g…"  [s2-a4] rectangle 600x42 · fill #fbeecb
  9. text "2 sentences to check"  [s2-rh] text 600x18 · 14px
  10. card  [s2-row-a0] rectangle 600x36 · fill #ffffff
    10.1. button ">"  [s2-open-a0] rectangle 26x26 · fill #ffffff
    10.2. text "uncited"  [s2-bad-a0] rectangle 112x22 · fill #f7dcd6
    10.3. text "BM25 performs better than BM25 when k is ..."  [s2-txt-a0] text 350x15 · 12px
    10.4. text "to check"  [s2-dec-a0] text 70x14 · 11px
  11. card  [s2-row-a4] rectangle 600x166 · fill #ffffff
    11.1. button "v"  [s2-open-a4] rectangle 26x26 · fill #ffffff
    11.2. text "weakly grounded"  [s2-bad-a4] rectangle 112x22 · fill #fbeecb
    11.3. text "We find that using a similar configuration ..."  [s2-txt-a4] text 350x15 · 12px
    11.4. text "to check"  [s2-dec-a4] text 70x14 · 11px
    11.5. text "It cites passage 10, which ranked low for your …"  [s2-why-a4] text 540x30 · 12px
    11.6. button "Accept"  [s2-acc-a4] rectangle 92x28 · fill #ffffff
    11.7. button "Reject"  [s2-rej-a4] rectangle 92x28 · fill #ffffff
    11.8. button "Edit"  [s2-edit-a4] rectangle 92x28 · fill #ffffff
    11.9. text "Accept: it stands. Reject: the sources do not s…"  [s2-hint-a4] text 540x14 · 11px
  12. input "Ask a question"  [s2-ask] rectangle 490x46 · fill #ffffff
  13. button "Send"  [s2-send] rectangle 100x46 · fill #4a3fa6
  14. card  [s2-col] rectangle 432x780 · fill #f8f7f3
    14.1. text "Passage 10"  [s2-ph] text 300x19 · 15px
    14.2. button "x"  [s2-pclose] rectangle 28x28 · fill #ffffff
    14.3. text "Dense Passage Retrieval, 2020 · page 6 · cited …"  [s2-pc] text 400x15 · 12px
    14.4. card  [s2-pbox] rectangle 400x450 · fill #ffffff
      14.4.1. text "... The middle block is the in-batch negative t…"  [s2-p0] text 372x32 · 13px
      14.4.2. text "We find that using a similar configuration (7 g…"  [s2-pm] rectangle 380x76 · fill #e9e6fa
      14.4.3. text "The key difference between the two is whether t…"  [s2-p1] text 372x49 · 13px
      14.4.4. text "The whole passage. It ends on page 6."  [s2-pmore] text 372x14 · 11px
    14.5. button "Open in the Library, at page 6"  [s2-pshow] rectangle 230x28 · fill #4a3fa6
    14.6. text "Reviewer: the passage opens in full (today: its…"  [s2-n1] text 400x105 · 12px

### Screen 3 "S3 — The document in the Library, at the passage"  [s3] frame 1280x820 · not approved yet
  1. header  [s3-hdr] rectangle 1280x40 · fill #f8f7f3
    1.1. button "Chat"  [s3-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s3-lib] rectangle 90x28 · fill #4a3fa6
    1.3. button "Graph"  [s3-graph] rectangle 90x28 · fill #f8f7f3
  2. button "< Back to the answer"  [s3-back] rectangle 210x28 · fill #ffffff
  3. text "Dense Passage Retrieval for Open-Domain Questio…"  [s3-title] text 570x20 · 16px
  4. text "Vladimir Karpukhin et al. · 2020"  [s3-by] text 500x15 · 12px
  5. button "Passages"  [s3-tabs1] rectangle 110x30 · fill #4a3fa6
  6. button "Keywords"  [s3-tabs2] rectangle 110x30 · fill #ffffff
  7. button "Details"  [s3-tabs3] rectangle 110x30 · fill #ffffff
  8. list-item "page 5 5.1 Main Results: Table 2 compares ..."  [s3-b0] rectangle 560x46 · fill #ffffff
  9. list-item "page 6 5.2 Ablation Study on Model Training ..."  [s3-b1] rectangle 560x46 · fill #ffffff
  10. list-item "page 6 The middle block is the in-batch ..."  [s3-b2] rectangle 560x46 · fill #e9e6fa
  11. list-item "page 6 Impact of gold passages ..."  [s3-b3] rectangle 560x46 · fill #ffffff
  12. list-item "page 7 5.3 Qualitative Analysis ..."  [s3-b4] rectangle 560x46 · fill #ffffff
  13. text "Reviewer: the list on the left is the page the …"  [s3-n1] text 560x120 · 12px
  14. card  [s3-view] rectangle 656x746 · fill #f8f7f3
    14.1. button "<"  [s3-prev] rectangle 30x28 · fill #ffffff
    14.2. text "Page 6 of 13"  [s3-pg] text 90x15 · 12px
    14.3. button ">"  [s3-next] rectangle 30x28 · fill #ffffff
    14.4. button "Show as text"  [s3-text] rectangle 126x28 · fill #ffffff
    14.5. image "The page as printed"  [s3-img] rectangle 480x680 · fill #ffffff
      14.5.1. text "The passage, tinted where its words are on the …"  [s3-mark] rectangle 206x92 · fill #e9e6fa

### Screen 4 "S4 — An uncited sentence: nearest passages, not…"  [s4] frame 1280x820 · not approved yet
  1. header  [s4-hdr] rectangle 1280x40 · fill #f8f7f3
    1.1. button "Chat"  [s4-chat] rectangle 90x28 · fill #4a3fa6
    1.2. button "Library"  [s4-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s4-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s4-rail] rectangle 200x780 · fill #f8f7f3
    2.1. button "New chat"  [s4-new] rectangle 176x30 · fill #ffffff
    2.2. list-item "How does dense passage ..."  [s4-c0] rectangle 176x34 · fill #efece5
    2.3. list-item "What is a Neural Turing ..."  [s4-c1] rectangle 176x34 · fill #f8f7f3
    2.4. list-item "How does ColBERT score ..."  [s4-c2] rectangle 176x34 · fill #f8f7f3
  3. text "How does dense passage retrieval compare with B…"  [s4-q] rectangle 430x34 · fill #efece5
  4. text "BM25 performs better than BM25 when k is small …"  [s4-a0] rectangle 600x25 · fill #e9e6fa
  5. text "59.1% for top-20 accuracy on Natural Questions)…"  [s4-a1] rectangle 600x25 · fill #ffffff
  6. text "Our dense retriever outperforms a strong Lucene…"  [s4-a2] rectangle 600x42 · fill #ffffff
  7. text "The gap is especially large when k is small [3]."  [s4-a3] rectangle 600x25 · fill #ffffff
  8. text "We find that using a similar configuration (7 g…"  [s4-a4] rectangle 600x42 · fill #fbeecb
  9. text "2 sentences to check"  [s4-rh] text 600x18 · 14px
  10. card  [s4-row-a0] rectangle 600x166 · fill #ffffff
    10.1. button "v"  [s4-open-a0] rectangle 26x26 · fill #ffffff
    10.2. text "uncited"  [s4-bad-a0] rectangle 112x22 · fill #f7dcd6
    10.3. text "BM25 performs better than BM25 when k is ..."  [s4-txt-a0] text 350x15 · 12px
    10.4. text "to check"  [s4-dec-a0] text 70x14 · 11px
    10.5. text "It names no source. The passages beside it are …"  [s4-why-a0] text 540x30 · 12px
    10.6. button "Accept"  [s4-acc-a0] rectangle 92x28 · fill #ffffff
    10.7. button "Reject"  [s4-rej-a0] rectangle 92x28 · fill #ffffff
    10.8. button "Edit"  [s4-edit-a0] rectangle 92x28 · fill #ffffff
    10.9. text "Accept: it stands. Reject: the sources do not s…"  [s4-hint-a0] text 540x14 · 11px
  11. card  [s4-row-a4] rectangle 600x36 · fill #ffffff
    11.1. button ">"  [s4-open-a4] rectangle 26x26 · fill #ffffff
    11.2. text "weakly grounded"  [s4-bad-a4] rectangle 112x22 · fill #fbeecb
    11.3. text "We find that using a similar configuration ..."  [s4-txt-a4] text 350x15 · 12px
    11.4. text "to check"  [s4-dec-a4] text 70x14 · 11px
  12. input "Ask a question"  [s4-ask] rectangle 490x46 · fill #ffffff
  13. button "Send"  [s4-send] rectangle 100x46 · fill #4a3fa6
  14. card  [s4-col] rectangle 432x780 · fill #f8f7f3
    14.1. text "Nearest passages"  [s4-ph] text 340x19 · 15px
    14.2. button "x"  [s4-pclose] rectangle 28x28 · fill #ffffff
    14.3. text "Not cited by the answer. Shown because they are…"  [s4-note] rectangle 400x52 · fill #fbeecb
    14.4. card  [s4-r0] rectangle 400x196 · fill #ffffff
      14.4.1. text "Dense Passage Retrieval, 2020 · page 5"  [s4-r0c] text 372x15 · 12px
      14.4.2. text "With the exception of SQuAD, DPR performs consi…"  [s4-r0m] rectangle 380x94 · fill #ffffff
      14.4.3. button "Open in the Library, at page 5"  [s4-r0b] rectangle 220x28 · fill #ffffff
    14.5. button "> Dense Passage Retrieval, 2020 · page 7"  [s4-r1] rectangle 400x36 · fill #ffffff
    14.6. button "> Dense Passage Retrieval, 2020 · page 12"  [s4-r2] rectangle 400x36 · fill #ffffff
    14.7. text "Reviewer: this is what the search returns for t…"  [s4-n1] text 400x120 · 12px

### Screen 5 "S5 — A past chat: the passage found again, or n…"  [s5] frame 1280x820 · not approved yet
  1. header  [s5-hdr] rectangle 1280x40 · fill #f8f7f3
    1.1. button "Chat"  [s5-chat] rectangle 90x28 · fill #4a3fa6
    1.2. button "Library"  [s5-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s5-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s5-rail] rectangle 200x780 · fill #f8f7f3
    2.1. button "New chat"  [s5-new] rectangle 176x30 · fill #ffffff
    2.2. list-item "How does dense passage ..."  [s5-c0] rectangle 176x34 · fill #efece5
    2.3. list-item "What is a Neural Turing ..."  [s5-c1] rectangle 176x34 · fill #f8f7f3
    2.4. list-item "How does ColBERT score ..."  [s5-c2] rectangle 176x34 · fill #f8f7f3
  3. text "How does dense passage retrieval compare with B…"  [s5-q] rectangle 430x34 · fill #efece5
  4. text "BM25 performs better than BM25 when k is small …"  [s5-a0] rectangle 600x25 · fill #ffffff
  5. text "59.1% for top-20 accuracy on Natural Questions)…"  [s5-a1] rectangle 600x25 · fill #ffffff
  6. text "Our dense retriever outperforms a strong Lucene…"  [s5-a2] rectangle 600x42 · fill #ffffff
  7. text "The gap is especially large when k is small [3]."  [s5-a3] rectangle 600x25 · fill #ffffff
  8. text "We find that using a similar configuration (7 g…"  [s5-a4] rectangle 600x42 · fill #fbeecb
  9. text "2 sentences to check"  [s5-rh] text 600x18 · 14px
  10. card  [s5-row-a0] rectangle 600x36 · fill #ffffff
    10.1. button ">"  [s5-open-a0] rectangle 26x26 · fill #ffffff
    10.2. text "uncited"  [s5-bad-a0] rectangle 112x22 · fill #f7dcd6
    10.3. text "BM25 performs better than BM25 when k is ..."  [s5-txt-a0] text 350x15 · 12px
    10.4. text "to check"  [s5-dec-a0] text 70x14 · 11px
  11. card  [s5-row-a4] rectangle 600x166 · fill #ffffff
    11.1. button "v"  [s5-open-a4] rectangle 26x26 · fill #ffffff
    11.2. text "weakly grounded"  [s5-bad-a4] rectangle 112x22 · fill #fbeecb
    11.3. text "We find that using a similar configuration ..."  [s5-txt-a4] text 350x15 · 12px
    11.4. text "to check"  [s5-dec-a4] text 70x14 · 11px
    11.5. text "It cites passage 10, which ranked low for your …"  [s5-why-a4] text 540x30 · 12px
    11.6. button "Accept"  [s5-acc-a4] rectangle 92x28 · fill #ffffff
    11.7. button "Reject"  [s5-rej-a4] rectangle 92x28 · fill #ffffff
    11.8. button "Edit"  [s5-edit-a4] rectangle 92x28 · fill #ffffff
    11.9. text "Accept: it stands. Reject: the sources do not s…"  [s5-hint-a4] text 540x14 · 11px
  12. input "Ask a question"  [s5-ask] rectangle 490x46 · fill #ffffff
  13. button "Send"  [s5-send] rectangle 100x46 · fill #4a3fa6
  14. card  [s5-col] rectangle 432x780 · fill #f8f7f3
    14.1. text "Passage 10"  [s5-ph] text 300x19 · 15px
    14.2. button "x"  [s5-pclose] rectangle 28x28 · fill #ffffff
    14.3. text "Dense Passage Retrieval, 2020 · page 6 · cited …"  [s5-pc] text 400x15 · 12px
    14.4. text "Found again in the document by its opening word…"  [s5-ok] rectangle 400x40 · fill #efece5
    14.5. card  [s5-pbox] rectangle 400x170 · fill #ffffff
      14.5.1. text "... We find that using a similar configuration …"  [s5-p0] text 372x49 · 13px
    14.6. button "Open in the Library, at page 6"  [s5-pshow] rectangle 230x28 · fill #4a3fa6
    14.7. text "Or, when it is not found"  [s5-or] text 400x15 · 12px
    14.8. card  [s5-gone] rectangle 400x128 · fill #ffffff
      14.8.1. text "This passage is no longer in the document: it w…"  [s5-gone1] text 372x30 · 12px
      14.8.2. text ""The middle block is the in-batch negative trai…"  [s5-gone2] text 372x30 · 12px
      14.8.3. button "Open the document"  [s5-gone3] rectangle 200x28 · fill #ffffff
    14.9. text "Reviewer: an answer keeps the document and the …"  [s5-n1] text 400x75 · 12px

### Navigation (2)
  card [s1-row-a4] → screen "S2 — A weakly grounded sentence…" [s2]   (via sidebar [s2-rail], arrow [go-open])
  button "Open in the Library, at page 6" [s2-pshow] → screen "S3 — The document in the Librar…" [s3]   (via list-item "page 6 The middle block is the …" [s3-b2], arrow [go-lib])
```
