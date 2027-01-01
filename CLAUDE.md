# Agentic ML Team

Design: `docs/Agentic_ML_Team_Design_Doc.md`. Terms: `docs/GLOSSARY.md`.
Decisions: `docs/adr/`. Setup and commands: `README.md`.

## Workflow

1. `/to-spec` turns a discussion or doc into a spec issue.
2. `/to-tickets` splits the spec into issues labelled `ready-for-agent`.
3. Pick a ticket whose blockers are all closed. Work on one branch per ticket,
   `ticket/<number>-<slug>`, cut from the latest `main`.
4. Open a pull request whose description says `Closes #<number>`. CI must pass.
5. A separate review session checks the pull request before it merges (below).
6. Merge the pull request once CI is green and the review's findings are fixed. This is Pallav's
   standing rule: don't wait for Pallav. Never merge with a failed or unfinished check.

## Sessions

- **One worktree per session.** Every session works in its own git worktree under
  `.claude/worktrees/`, on its `ticket/<number>-<slug>` branch. The main checkout stays on
  `main` and is never used for ticket work.
- **One fresh session per ticket.** A session starts a ticket with a clean context and ends
  when the ticket's pull request merges. Its worktree is removed after the merge.
- **Whole ticket up front.** A session gets the issue, the planning doc sections it cites
  (`docs/planning/`) and these rules at the start, and runs to an open pull request without
  checking back. Ask Pallav only where the ticket or these rules require it (for example a
  key, an approval, or a test that seems wrong).
- **Review before the merge.** A separate review session, not the author, checks each pull
  request against the issue's acceptance criteria one by one and against `docs/planning/`,
  and posts its findings on the pull request. The author fixes them before the pull request
  merges.
- **No full local test run inside a ticket.** Run only the tests for the files you changed,
  plus any the issue names, and rely on CI for the full suite. The gate (`pytest -m gate`)
  runs only when the ticket asks for it.
- **One review round per pull request.** The reviewer checks once, the author fixes everything
  in one push, and the pull request merges on green CI.

## Tests

Never delete, skip, xfail or weaken an existing test, or loosen an assertion, to make checks
pass. Fix the code instead. If a test is genuinely wrong, stop and explain it in the pull
request description, for Pallav to decide. Such a pull request waits for Pallav's answer.

When a ticket changes behaviour on purpose, update the affected tests to check the new
behaviour just as strictly, and list each changed test in the pull request description.

## Branches

Don't push directly to `main`, except for trivial docs fixes Pallav asks for.

## Keys

Name every key a ticket needs up front. Put placeholders in `.env.example`; real values go
only in `.env`, which is never committed.
