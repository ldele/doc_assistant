<script lang="ts">
  import Markdown from './Markdown.svelte'

  // A cited passage, as formatted text: the Markdown the indexer wrote (`## **7 Conclusion**`)
  // read as a heading in bold, not as its marks. It goes through Markdown.svelte, the app's one
  // `{@html}` (docs/security.md S-3), as `plain`: sanitized more strictly than an answer (its links
  // and pictures go, their text stays), and nothing in it is turned into a citation.
  //
  // `raw` shows the text exactly as stored. SourceCard asks for it when the passage holds text
  // written to an AI assistant (A2): formatting could hide such text (a comment, a tag), and the
  // reader must see what the warning is about.
  let { text, raw = false }: { text: string; raw?: boolean } = $props()
</script>

{#if raw}
  <p class="passage raw">{text}</p>
{:else}
  <div class="passage"><Markdown source={text} plain allowedLinks={[]} /></div>
{/if}

<style>
  .passage {
    margin: 0.4rem 0 0;
    font-size: 0.86rem;
    color: var(--fg-2);
    font-family: var(--font-serif);
    line-height: 1.55;
    overflow-wrap: anywhere;
  }
  .raw {
    white-space: pre-wrap;
  }
  /* Markdown's own reading measure and spacing are an answer's; a passage fills its card. */
  .passage :global(.md) {
    max-width: none;
    line-height: inherit;
  }
  .passage :global(p) {
    margin: 0 0 0.45em;
  }
  .passage :global(:last-child) {
    margin-bottom: 0;
  }
  /* A heading inside a passage is a section title of the paper, not of this panel: the passage's
     own size, in bold. */
  .passage :global(h1),
  .passage :global(h2),
  .passage :global(h3),
  .passage :global(h4),
  .passage :global(h5),
  .passage :global(h6) {
    font-size: inherit;
    font-weight: 600;
    color: var(--fg);
    margin: 0 0 0.3em;
  }
  .passage :global(ul),
  .passage :global(ol) {
    margin: 0 0 0.45em;
    padding-left: 1.2rem;
  }
  .passage :global(table) {
    border-collapse: collapse;
    font-size: 0.8rem;
  }
  .passage :global(th),
  .passage :global(td) {
    border: 1px solid var(--border);
    padding: 0.1rem 0.3rem;
  }
  .passage :global(code) {
    font-size: 0.9em;
  }
</style>
