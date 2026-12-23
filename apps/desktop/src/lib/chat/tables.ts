// The Markdown an answer or a passage is written in, with its tables dressed: each in a box that
// scrolls by itself when nothing else helps, each cell carrying its column's name, so that a narrow
// window can lay a row out as a card (Markdown.svelte's styles). Pure, so `node:test` runs it
// (tables.test.ts); Markdown.svelte sanitizes what comes out.
import { Marked, type Tokens } from 'marked'

/** From this many columns a table turns into cards when it is narrow; fewer still fit side by side. */
export const MANY_COLUMNS = 4

const attr = (html: string): string => html.replace(/<[^>]*>/g, '').replace(/"/g, '&quot;').trim()

export const markdown = new Marked({
  renderer: {
    table(token: Tokens.Table): string {
      const heads = token.header.map((c) => this.parser.parseInline(c.tokens))
      const align = (i: number) => (token.align[i] ? ` align="${token.align[i]}"` : '')
      const head = heads.map((h, i) => `<th role="columnheader"${align(i)}>${h}</th>`).join('')
      const body = token.rows
        .map((cells) => {
          const tds = cells.map(
            (c, i) => `<td role="cell" data-label="${attr(heads[i] ?? '')}"${align(i)}>${this.parser.parseInline(c.tokens)}</td>`,
          )
          return `<tr role="row">${tds.join('')}</tr>`
        })
        .join('')
      const many = token.header.length >= MANY_COLUMNS ? ' many' : ''
      // The roles are spelled out because a table laid out as cards loses them in some browsers.
      return `<div class="tablebox${many}"><table role="table"><thead role="rowgroup"><tr role="row">${head}</tr></thead><tbody role="rowgroup">${body}</tbody></table></div>\n`
    },
  },
})
