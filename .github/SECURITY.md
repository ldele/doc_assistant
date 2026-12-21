<!-- status: active · updated: 2026-12-21 · class: living -->

# Security policy

Provenote (`doc_assistant`) is a local-first desktop app with one maintainer. It runs on your
machine, reads your documents and talks to the model provider you choose.

## Reporting a vulnerability

Report it privately, through GitHub:
[**Report a vulnerability**](https://github.com/ldele/doc_assistant/security/advisories/new).
Please do not open a public issue, discussion or pull request for it.

A useful report gives:

- the version (Settings → Updates, or the installer's file name) and your operating system;
- what an attacker needs: a document in the library, a web page open in your browser, another
  program on the same machine, or an AI program connected through MCP;
- the steps that reproduce it, and what it lets the attacker read, change or run.

Replies are best effort, from one person. You will hear whether the report is accepted, and the
fix ships in a release whose notes name it. Credit is yours to take or decline.

## Supported versions

Fixes land in the next release only. Earlier releases get no patches: update to the
[latest release](https://github.com/ldele/doc_assistant/releases/latest).

## Scope

The attackers the app defends against, and what it leaves out on purpose (encryption at rest, a
hostile model provider, several users on one server), are set out in the
[threat model](../docs/security.md#1--threat-model). A report about something listed there as
out of scope or by design is still welcome if it shows a cost the note does not state.
