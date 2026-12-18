---
name: to-spec
description: Turn the current conversation and repo state into a spec and publish it as a GitHub issue. Use when the user asks for a spec of work that has already been discussed or written up in docs/.
---

# To spec

Write down what is already known. Don't interview the user: anything undecided
goes under Open questions, with the default you would pick.

## Steps

1. **Read.** Look at the code the work touches, `docs/GLOSSARY.md` and the
   relevant `docs/adr/`. Use glossary terms. Where the request conflicts with an
   ADR, say so rather than quietly choosing one.
2. **Choose test seams.** A seam is the interface the tests drive. Reuse existing
   seams, test at the highest level that works, and add as few as possible; one
   is ideal.
3. **Confirm the seams with the user.** This is the only question to ask. Wait
   for the answer.
4. **Write the spec** from the template. Describe behaviour and decisions, not
   file paths or code, which go stale. A schema or type is fine where it states a
   decision more precisely than prose.
5. **Publish** to `pallavsemwal/agentic-ml-team`, labelled `spec` and
   `ready-for-agent`. Create a label if it is missing. Give the user the link.

## Template

```markdown
## Problem statement
The problem as the user experiences it.

## Solution
What the user will have once this is done.

## User-facing behaviour
Numbered, observable behaviours, including failures and limits.

## Implementation decisions
Modules, interfaces, schema and contracts. Link the ADR behind each one.

## Test seams
Each confirmed seam, what is real and what is faked behind it, and what it covers.

## Out of scope

## Open questions
Each with a suggested default.
```
