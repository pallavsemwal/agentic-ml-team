# Agentic ML Team

Design: `docs/Agentic_ML_Team_Design_Doc.md`. Terms: `docs/GLOSSARY.md`.
Decisions: `docs/adr/`. Setup and commands: `README.md`.

## Workflow

1. `/to-spec` turns a discussion or doc into a spec issue.
2. `/to-tickets` splits the spec into issues labelled `ready-for-agent`.
3. Pick a ticket whose blockers are all closed. Work on one branch per ticket,
   `ticket/<number>-<slug>`, cut from the latest `main`.
4. Open a pull request whose description says `Closes #<number>`. CI must pass.
5. Pallav reviews and merges. Don't merge pull requests yourself.

## Tests

Never delete, skip, xfail or weaken an existing test, or loosen an assertion, to make checks
pass. Fix the code instead. If a test is genuinely wrong, stop and explain it in the pull
request description, for Pallav to decide.

When a ticket changes behaviour on purpose, update the affected tests to check the new
behaviour just as strictly, and list each changed test in the pull request description.

## Branches

Don't push directly to `main`, except for trivial docs fixes Pallav asks for.
