// What a document says it is about (interface review item 13). Mirrors `apps/api/models/abstract.py`.

/** One paragraph. `label` is a structured abstract's (*Methods*); `cut`: it goes on in the document. */
export interface AbstractPart {
  label: string | null
  text: string
  cut: boolean
}

/** `none`: no labelled abstract in the text; `no_text`: the extracted text is not on disk. */
export interface DocumentAbstract {
  document_id: string
  state: 'found' | 'none' | 'no_text'
  parts: AbstractPart[]
}
