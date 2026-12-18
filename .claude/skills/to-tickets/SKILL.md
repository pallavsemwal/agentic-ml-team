---
name: to-tickets
description: Split a spec issue, a docs file or the current conversation into small vertical-slice tickets and publish them as GitHub issues. Use when the user asks to break work into tickets or issues.
---

# To tickets

## Steps

1. **Read the source in full.** For an issue, include its comments.
2. **Read the code, `docs/GLOSSARY.md` and the relevant `docs/adr/`.** Look for
   prefactoring: make the change easy, then make the easy change. Prefactoring
   tickets come first.
3. **Slice vertically.** Each ticket is a tracer bullet: a thin path through every
   layer it needs, which can be tested and merged alone and finished in one
   session. "Add all the tables" is a layer; "a run is recorded and can be looked
   up" is a slice.
   - Exception: a mechanical change too wide to land at once. Add the new form,
     move callers over in batches, then remove the old form, keeping CI green.
4. **Set blockers.** List only tickets that genuinely have to merge first.
5. **Show the list to the user before publishing:** title, what it delivers and
   blockers for each. Ask whether the size and blockers look right, and revise
   until they approve.
6. **Publish** to `pallavsemwal/agentic-ml-team`, blockers first so that real issue
   numbers can be referenced. Label each `ready-for-agent`, creating the label if
   it is missing. Leave the parent spec issue open and unedited.

Acceptance criteria may add or tighten tests. If a ticket needs an existing test removed or
loosened, say so in the ticket and get the user's approval first; `CLAUDE.md` has the rule.

## Ticket template

Title: the behaviour delivered, in glossary terms.

```markdown
Parent: #<spec issue>
ADRs: <links, if any>

## What and why
The end-to-end behaviour this adds and why it matters. No file paths.

## Acceptance criteria
- [ ] Something a test or a command can check

## Test seam
Which of the spec's seams covers this.

## Blocked by
- #<number>, or "None"
```
