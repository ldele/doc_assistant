<!-- status: active · updated: 2026-12-24 (revision 1 drawn, waiting for the owner's markup) · class: living -->

# Wireframe: the help page (ROADMAP 119)

The scene is `help-page.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/help-page.excalidraw`, mark it up, and export it back over
the same file. Nothing is built.

**Revision 1, 2026-12-24.** Four screens:

1. **The help page, every entry closed** (`[s1]`)
2. **Provider & model: what stays on the page** (`[s2]`)
3. **The help page opened by a *Learn more* link** (`[s3]`)
4. **A search** (`[s4]`)

## Window, Settings page or side panel

| | A page in *Settings* (**recommended**) | A window of its own | A side panel |
|---|---|---|---|
| Works without internet, before the library is open | yes, the window already does | yes, to be built | yes, to be built |
| A link that opens one entry | yes, Settings already opens a page at a place | to be built | to be built |
| Stays beside what it explains | no: it covers the chat | no | **yes** |
| Links from *Provider & model*, the first to move | the page changes, *Back* returns | a window over a window | a panel over a window |
| Room to read | wide | wide | narrow |
| New parts to build and keep | one page | a window, its place and keyboard rules | a panel, on every screen |

The side panel's one gain is real: a person could read about a mark with the answer in view. The
source panel sits in that place today. If help is mostly opened from the chat, look at it again.

## What the drawing decides

- **Help is the last page in the list**, under *App* (`[s1-nav-help]`), and has its own search
  (`[s1-hfind]`) that reads the texts. *Search settings* finds an entry by its title only.
- **An entry is a line that opens in place** (`[s1-e-local]`). Several can be open.
- **A link names one entry** (`[s2-lm2]`). The page opens there, with that entry open, tinted and
  holding the keyboard (`[s3-e-local]`), and *Back* returns to the page it came from (`[s3-back]`).
- **A search shows only the entries that hold the word**, open (`[s4-e-healthy]`).
- **Stays on *Provider & model*:** the model, its state, the next step with its command, where the
  text goes, who bills, and each warning about a key or an address. A person sends text after
  reading that page, so what they must know before is never behind a link.
- **Moves:** *What to expect from a local model*, *What an answer sends* and *What was measured*.
- **A link says what it opens** (*What an answer sends*), not *Learn more*, so it reads well alone.

To decide with the drawing: the place (table above), whether the links carry the entry's name, and
whether the two searches stay apart.

## The first entries

Each text is kept in one place. *Source* names it; a text that repeats a fact of the code takes it
from there and is not typed again.

### Install Ollama and download a model

> Ollama is a free program that runs models on your computer. With a model running here, your
> questions and passages stay here.
>
> 1. Install it from ollama.com/download. It usually starts on its own.
> 2. Open a terminal and run `ollama pull llama3.1:8b`. The download is about 5 GB.
> 3. Come back to *Provider & model* and press *Check now*.
>
> Installing and downloading need the internet. Answering does not.

*Source:* the command and the size from one constant shared with *Provider & model*
(`screens/settings/ProviderForm.svelte`, the `install` snippet, today typed there).

### What to expect from a local model

> A model on this computer costs nothing and keeps your text here. How well it answers and cites
> depends on the model, and how fast on the computer.
>
> Measured on this app's public test set of 28 papers, on one computer. Take it as a hint, not a
> verdict:
>
> | | llama3.1:8b | qwen2.5:7b |
> |---|---|---|
> | Sentences that name a source | 89% | 54% |
> | Instructions planted in a document, resisted | 19 of 24 | 20 of 24 |
>
> A sentence without a source is marked *uncited*. A passage that speaks to an AI is marked too, and
> a link the answer was not given cannot be clicked.

*Source:* `tests/eval/baselines/release_0.8.0_chat_2026-11-24.md`, read again at each release.

### What an answer sends

> When a model writes an answer, it is sent:
>
> - your question
> - up to six earlier messages, answers included, when a follow-up is rewritten
> - the passages found for it, with their file name and page
> - a flagged answer, for its review
>
> With a model on this computer, all of that stays here. With a provider, it goes to that provider.
> A server you added sees it too, and may send it on.
>
> Searching your documents happens on this computer. *Evidence only*, and questions answered from
> the library's own records, call no model and send nothing.

*Source:* the list is `providers.sends()`, which leaves the last line out when the review has a model
of its own. The page shows that answer and does not keep a copy.

### What the marks and colours mean

> **In an answer**
>
> - **[3]** is the third passage the answer read. Press it to see it.
> - **Lilac**, under the pointer or while its passage is open: the sentence names a passage that
>   matched your question well.
> - **Amber**, *weakly grounded*: the passage it names matched your question poorly.
> - ***Uncited***: the sentence names no passage.
> - ***Unresolved citation***: it names one that was not given to it.
>
> None of these says that a sentence is true. Only reading the passage does.
>
> **On a source**
>
> - *Contains text addressed to an AI*: the passage speaks to a model, for example to give it an
>   order. The answer may have followed it.
> - *Relevance*, from 0 to 1: how well the passage matches the question. It does not judge the
>   paper.
> - *contested?* and *superseded?* are experiments, off unless you turn them on. Take them as a
>   reason to look.
>
> **In the bar at the bottom**
>
> - The first dot is the library, the second the model. Green: it answers, or it accepted your key.
>   Empty: not checked yet. The words beside it say what is wrong.

*Source:* one text file for the page. `lib/chat/claims.ts`, `lib/shell/modelstate.ts` and
`GLOSSARY.md` U-008 hold the rules it states, and a test should fail when a mark's name changes in
one and not in the other.

### What "healthy" means

> It is a rough sign of how much text came out of a file when it was indexed. It does not say that
> the text is right, nor that the document is good.
>
> - **Healthy:** about as much text as its pages should hold.
> - **Marginal:** little text for each page, or very short passages.
> - **Broken:** almost nothing came out. Often a scan, which is a picture of a page.
>
> What to do: open the document and look at a page beside its text. A scan needs text recognition
> first.

*Source:* `ingest/health.py`. On screen today, the Library summary says *flagged* for marginal and
broken together; the word *healthy* is met only in the chat's `/library` answers. The entry's title
should follow whichever word the screens keep.

## Wireframe

Reading: `screens 4 · components 161 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`; the
lint has no finding. The grey `-why` notes are the reviewer's, never built.

```text
## Wireframe reading
4 screens, 161 components, 1 connection, 0 annotations.
Approved: 0 of 4 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 — Help: every entry closed"  [s1] frame 1100x860 · not approved yet
  1. header  [s1-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s1-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s1-graph] rectangle 90x28 · fill #f8f7f3
  2. dialog "Settings"  [s1-win] rectangle 980x760 · fill #ffffff · over [s1], centre
    2.1. heading "Settings"  [s1-wtitle] text 200x25 · 20px
    2.2. button "x"  [s1-close] rectangle 28x28 · fill #ffffff
    2.3. sidebar  [s1-nav] rectangle 216x700 · fill #ffffff
      2.3.1. input "Search settings"  [s1-find] rectangle 196x32 · fill #ffffff
      2.3.2. list-item "Getting started"  [s1-nav-getting] rectangle 196x28 · fill #ffffff
      2.3.3. text "Library"  [s1-g1] text 180x14 · 11px
      2.3.4. list-item "Documents"  [s1-nav-documents] rectangle 196x28 · fill #ffffff
      2.3.5. list-item "Storage"  [s1-nav-storage] rectangle 196x28 · fill #ffffff
      2.3.6. list-item "Letter spacing"  [s1-nav-letter] rectangle 196x28 · fill #ffffff
      2.3.7. text "AI"  [s1-g4] text 180x14 · 11px
      2.3.8. list-item "Provider & model"  [s1-nav-provider] rectangle 196x28 · fill #ffffff
      2.3.9. list-item "MCP"  [s1-nav-mcp] rectangle 196x28 · fill #ffffff
      2.3.10. text "Answers"  [s1-g6] text 180x14 · 11px
      2.3.11. list-item "Retrieval"  [s1-nav-retrieval] rectangle 196x28 · fill #ffffff
      2.3.12. text "App"  [s1-g7] text 180x14 · 11px
      2.3.13. list-item "General"  [s1-nav-general] rectangle 196x28 · fill #ffffff
      2.3.14. list-item "Updates"  [s1-nav-updates] rectangle 196x28 · fill #ffffff
      2.3.15. list-item "Help"  [s1-nav-help] rectangle 196x28 · fill #efece5
    2.4. heading "Help"  [s1-ptitle] text 420x25 · 20px
    2.5. text "How Provenote works, in short entries. Everythi…"  [s1-blurb] text 690x15 · 12px
    2.6. input "Search help"  [s1-hfind] rectangle 700x34 · fill #ffffff
    2.7. text "Models"  [s1-grp0] text 300x15 · 12px
    2.8. button "> Install Ollama and download a model"  [s1-e-ollama] rectangle 700x30 · fill #ffffff
    2.9. button "> What to expect from a local model"  [s1-e-local] rectangle 700x30 · fill #ffffff
    2.10. button "> What an answer sends"  [s1-e-sends] rectangle 700x30 · fill #ffffff
    2.11. text "Reading an answer"  [s1-grp1] text 300x15 · 12px
    2.12. button "> What the marks and colours mean"  [s1-e-marks] rectangle 700x30 · fill #ffffff
    2.13. text "Library"  [s1-grp2] text 300x15 · 12px
    2.14. button "> What "healthy" means"  [s1-e-healthy] rectangle 700x30 · fill #ffffff
    2.15. text "Reviewer: a page of Settings, last in the list.…"  [s1-why] text 690x45 · 12px

### Screen 2 "S2 — Provider & model: what stays on the page"  [s2] frame 1100x860 · not approved yet
  1. header  [s2-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s2-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s2-graph] rectangle 90x28 · fill #f8f7f3
  2. dialog "Settings"  [s2-win] rectangle 980x760 · fill #ffffff · over [s2], centre
    2.1. heading "Settings"  [s2-wtitle] text 200x25 · 20px
    2.2. button "x"  [s2-close] rectangle 28x28 · fill #ffffff
    2.3. sidebar  [s2-nav] rectangle 216x700 · fill #ffffff
      2.3.1. input "Search settings"  [s2-find] rectangle 196x32 · fill #ffffff
      2.3.2. list-item "Getting started"  [s2-nav-getting] rectangle 196x28 · fill #ffffff
      2.3.3. text "Library"  [s2-g1] text 180x14 · 11px
      2.3.4. list-item "Documents"  [s2-nav-documents] rectangle 196x28 · fill #ffffff
      2.3.5. list-item "Storage"  [s2-nav-storage] rectangle 196x28 · fill #ffffff
      2.3.6. list-item "Letter spacing"  [s2-nav-letter] rectangle 196x28 · fill #ffffff
      2.3.7. text "AI"  [s2-g4] text 180x14 · 11px
      2.3.8. list-item "Provider & model"  [s2-nav-provider] rectangle 196x28 · fill #efece5
      2.3.9. list-item "MCP"  [s2-nav-mcp] rectangle 196x28 · fill #ffffff
      2.3.10. text "Answers"  [s2-g6] text 180x14 · 11px
      2.3.11. list-item "Retrieval"  [s2-nav-retrieval] rectangle 196x28 · fill #ffffff
      2.3.12. text "App"  [s2-g7] text 180x14 · 11px
      2.3.13. list-item "General"  [s2-nav-general] rectangle 196x28 · fill #ffffff
      2.3.14. list-item "Updates"  [s2-nav-updates] rectangle 196x28 · fill #ffffff
      2.3.15. list-item "Help"  [s2-nav-help] rectangle 196x28 · fill #ffffff
    2.4. heading "Provider & model"  [s2-ptitle] text 420x25 · 20px
    2.5. text "Which model writes the answers, where your text…"  [s2-blurb] text 690x15 · 12px
    2.6. text "Answering with"  [s2-ah] text 300x18 · 14px
    2.7. card  [s2-card] rectangle 700x196 · fill #ffffff
      2.7.1. button "llama3.1:8b v"  [s2-model] rectangle 190x30 · fill #ffffff
      2.7.2. text "on Ollama"  [s2-on] text 70x15 · 12px
      2.7.3. text "Not answering"  [s2-st] text 170x15 · 12px
      2.7.4. button "Check now"  [s2-check] rectangle 102x28 · fill #ffffff
      2.7.5. text "Your text stays on this computer. It costs noth…"  [s2-line] text 650x15 · 12px
      2.7.6. text "Next: install Ollama and start it, then downloa…"  [s2-n1] text 560x16 · 13px
      2.7.7. text "ollama pull llama3.1:8b"  [s2-cmd] rectangle 360x30 · fill #f8f7f3
      2.7.8. button "Copy"  [s2-copy] rectangle 70x30 · fill #ffffff
      2.7.9. button "How to install Ollama"  [s2-lm1] rectangle 190x28 · fill #ffffff
      2.7.10. button "What to expect from a local model"  [s2-lm2] rectangle 230x28 · fill #ffffff
    2.8. text "Cloud"  [s2-ch] text 300x18 · 14px
    2.9. text "Your questions and the passages found for them …"  [s2-sent] text 690x15 · 12px
    2.10. button "What an answer sends"  [s2-lm3] rectangle 190x28 · fill #ffffff
    2.11. card  [s2-p0] rectangle 700x44 · fill #ffffff
      2.11.1. text "Claude"  [s2-p0n] text 200x16 · 13px
      2.11.2. text "No key yet"  [s2-p0f] text 160x15 · 12px
      2.11.3. button "Add a key"  [s2-p0b] rectangle 106x28 · fill #ffffff
    2.12. card  [s2-p1] rectangle 700x44 · fill #ffffff
      2.12.1. text "Another provider"  [s2-p1n] text 200x16 · 13px
      2.12.2. text "No key yet"  [s2-p1f] text 160x15 · 12px
      2.12.3. button "Add a key"  [s2-p1b] rectangle 106x28 · fill #ffffff
    2.13. text "Reviewer: stays: the model, its state, the next…"  [s2-why] text 690x45 · 12px

### Screen 3 "S3 — Help: opened by a Learn more link"  [s3] frame 1100x860 · not approved yet
  1. header  [s3-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s3-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s3-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s3-graph] rectangle 90x28 · fill #f8f7f3
  2. dialog "Settings"  [s3-win] rectangle 980x760 · fill #ffffff · over [s3], centre
    2.1. heading "Settings"  [s3-wtitle] text 200x25 · 20px
    2.2. button "x"  [s3-close] rectangle 28x28 · fill #ffffff
    2.3. sidebar  [s3-nav] rectangle 216x700 · fill #ffffff
      2.3.1. input "Search settings"  [s3-find] rectangle 196x32 · fill #ffffff
      2.3.2. list-item "Getting started"  [s3-nav-getting] rectangle 196x28 · fill #ffffff
      2.3.3. text "Library"  [s3-g1] text 180x14 · 11px
      2.3.4. list-item "Documents"  [s3-nav-documents] rectangle 196x28 · fill #ffffff
      2.3.5. list-item "Storage"  [s3-nav-storage] rectangle 196x28 · fill #ffffff
      2.3.6. list-item "Letter spacing"  [s3-nav-letter] rectangle 196x28 · fill #ffffff
      2.3.7. text "AI"  [s3-g4] text 180x14 · 11px
      2.3.8. list-item "Provider & model"  [s3-nav-provider] rectangle 196x28 · fill #ffffff
      2.3.9. list-item "MCP"  [s3-nav-mcp] rectangle 196x28 · fill #ffffff
      2.3.10. text "Answers"  [s3-g6] text 180x14 · 11px
      2.3.11. list-item "Retrieval"  [s3-nav-retrieval] rectangle 196x28 · fill #ffffff
      2.3.12. text "App"  [s3-g7] text 180x14 · 11px
      2.3.13. list-item "General"  [s3-nav-general] rectangle 196x28 · fill #ffffff
      2.3.14. list-item "Updates"  [s3-nav-updates] rectangle 196x28 · fill #ffffff
      2.3.15. list-item "Help"  [s3-nav-help] rectangle 196x28 · fill #efece5
    2.4. heading "Help"  [s3-ptitle] text 420x25 · 20px
    2.5. button "< Back to Provider & model"  [s3-back] rectangle 206x28 · fill #ffffff
    2.6. text "How Provenote works, in short entries. Everythi…"  [s3-blurb] text 690x15 · 12px
    2.7. input "Search help"  [s3-hfind] rectangle 700x34 · fill #ffffff
    2.8. text "Models"  [s3-grp0] text 300x15 · 12px
    2.9. button "> Install Ollama and download a model"  [s3-e-ollama] rectangle 700x30 · fill #ffffff
    2.10. button "v What to expect from a local model"  [s3-e-local] rectangle 700x30 · fill #e9e6fa
    2.11. text "A model on this computer costs nothing and keep…"  [s3-b1] text 660x32 · 13px
    2.12. text "Measured on this app's public test set of 28 pa…"  [s3-b2] text 660x32 · 13px
    2.13. table "2 models x 2 measures: sentences with a citatio…"  [s3-b3] rectangle 650x104 · fill #ffffff
    2.14. text "A sentence without a source is marked uncited. …"  [s3-b4] text 660x32 · 13px
    2.15. button "> What an answer sends"  [s3-e-sends] rectangle 700x30 · fill #ffffff
    2.16. text "Reading an answer"  [s3-grp1] text 300x15 · 12px
    2.17. button "> What the marks and colours mean"  [s3-e-marks] rectangle 700x30 · fill #ffffff
    2.18. text "Library"  [s3-grp2] text 300x15 · 12px
    2.19. button "> What "healthy" means"  [s3-e-healthy] rectangle 700x30 · fill #ffffff
    2.20. text "Reviewer: the link names one entry. The page sc…"  [s3-why] text 690x30 · 12px

### Screen 4 "S4 — Help: a search"  [s4] frame 1100x860 · not approved yet
  1. header  [s4-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s4-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s4-lib] rectangle 90x28 · fill #f8f7f3
    1.3. button "Graph"  [s4-graph] rectangle 90x28 · fill #f8f7f3
  2. dialog "Settings"  [s4-win] rectangle 980x760 · fill #ffffff · over [s4], centre
    2.1. heading "Settings"  [s4-wtitle] text 200x25 · 20px
    2.2. button "x"  [s4-close] rectangle 28x28 · fill #ffffff
    2.3. sidebar  [s4-nav] rectangle 216x700 · fill #ffffff
      2.3.1. input "Search settings"  [s4-find] rectangle 196x32 · fill #ffffff
      2.3.2. list-item "Getting started"  [s4-nav-getting] rectangle 196x28 · fill #ffffff
      2.3.3. text "Library"  [s4-g1] text 180x14 · 11px
      2.3.4. list-item "Documents"  [s4-nav-documents] rectangle 196x28 · fill #ffffff
      2.3.5. list-item "Storage"  [s4-nav-storage] rectangle 196x28 · fill #ffffff
      2.3.6. list-item "Letter spacing"  [s4-nav-letter] rectangle 196x28 · fill #ffffff
      2.3.7. text "AI"  [s4-g4] text 180x14 · 11px
      2.3.8. list-item "Provider & model"  [s4-nav-provider] rectangle 196x28 · fill #ffffff
      2.3.9. list-item "MCP"  [s4-nav-mcp] rectangle 196x28 · fill #ffffff
      2.3.10. text "Answers"  [s4-g6] text 180x14 · 11px
      2.3.11. list-item "Retrieval"  [s4-nav-retrieval] rectangle 196x28 · fill #ffffff
      2.3.12. text "App"  [s4-g7] text 180x14 · 11px
      2.3.13. list-item "General"  [s4-nav-general] rectangle 196x28 · fill #ffffff
      2.3.14. list-item "Updates"  [s4-nav-updates] rectangle 196x28 · fill #ffffff
      2.3.15. list-item "Help"  [s4-nav-help] rectangle 196x28 · fill #efece5
    2.4. heading "Help"  [s4-ptitle] text 420x25 · 20px
    2.5. text "How Provenote works, in short entries. Everythi…"  [s4-blurb] text 690x15 · 12px
    2.6. input "scan"  [s4-hfind] rectangle 700x34 · fill #ffffff
    2.7. text "1 entry has "scan""  [s4-count] text 400x15 · 12px
    2.8. button "v What "healthy" means"  [s4-e-healthy] rectangle 700x30 · fill #e9e6fa
    2.9. text "It is a rough sign of how much text came out of…"  [s4-b1] text 660x32 · 13px
    2.10. text "Healthy: about as much text as its pages should…"  [s4-b2] text 660x49 · 13px
    2.11. text "What to do: open the document and look at a pag…"  [s4-b3] text 660x32 · 13px
    2.12. button "Show flagged documents"  [s4-b4] rectangle 220x28 · fill #ffffff
    2.13. text "Reviewer: the search reads titles and texts, an…"  [s4-why] text 690x45 · 12px

### Navigation (1)
  button "What to expect from a local mod…" [s2-lm2] → screen "S3 — Help: opened by a Learn mo…" [s3]   (via dialog "Settings" [s3-win], arrow [go-learn])
```
