# Repository guidance

## Agent skills

### Issue tracker

Before reading, creating, or updating tickets, read [`docs/agents/issue-tracker.md`](docs/agents/issue-tracker.md). Issues and specs live in GitHub Issues for `barnabyg/musubiGui`.

### Triage labels

Before triaging or changing triage labels, read [`docs/agents/triage-labels.md`](docs/agents/triage-labels.md). Use the five default triage labels.

### Domain docs

Before exploring the codebase, read [`docs/agents/domain.md`](docs/agents/domain.md). Use the single-context layout: root `GLOSSARY.md` and `docs/adr/`, when present.

## Verification

The canonical check is `npm.cmd run verify`. Before checking a change, read `docs/verification.md`, which also gives the focused commands for one file or one test case.

Before pushing a UI change or an application default change, follow the [browser pre-push check](docs/verification.md#browser-pre-push-check).

## Project hygiene

For shared audit setup, status and retries, see [project hygiene](docs/agents/hygiene.md).
