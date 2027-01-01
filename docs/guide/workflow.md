# Tests and workflow

## Tests

| Command | When |
| --- | --- |
| `uv run pytest` | Often. Under a minute; needs no Docker, Postgres or key |
| `uv run pytest tests/test_llm.py` | For the file you are changing. Runs its slow tests too |
| `uv run pytest --full` | Rarely. CI runs everything for you |
| `uv run pytest -m gate` | Only when a ticket asks. Needs Docker, Postgres and a Kaggle key in `~/.kaggle` |

Slow tests need Docker running and Postgres started: `docker compose up -d --wait postgres`. They
use a throwaway database, so your runs are safe. Tests talk to fake Claude and OpenAI servers, so
they cost nothing. From your `.env` they use only `MLTEAM_DATABASE_URL`, to find the Postgres server.

If a quick test fails with "mark the test @pytest.mark.slow", it used Docker or Postgres and needs
that marker.

Before you push:

```sh
uv run ruff check .
uv run ruff format .
uv run mypy
```

## From ticket to merge

1. Pick an issue labelled `ready-for-agent` whose blockers are all closed.
2. Make a worktree and branch from the latest `main`:

   ```sh
   git fetch origin
   git worktree add --no-track -b ticket/<number>-<slug> .claude/worktrees/<number>-<slug> origin/main
   ```

3. Change the code and its tests. Run only the tests for what you changed.
4. Push, and open a pull request that says `Closes #<number>`.
5. A separate review session checks it once. Fix everything in one push.
6. Merge it when CI is green and the findings are fixed. No need to wait for Pallav.

A new worktree has no `.env` or installed packages. Copy your `.env` into it and run `uv sync`.
Remove the worktree after the merge: `git worktree remove .claude/worktrees/<number>-<slug>`.

## Rules that matter most

- Never push to `main`, or merge a pull request whose CI is not green.
- Never delete, skip or weaken a test to make it pass. If a test is wrong, say so in the pull
  request.
- If behaviour changes on purpose, update its tests and list them in the pull request.
- Never commit keys. New settings get a placeholder in `.env.example`.

The full rules are in [`CLAUDE.md`](../../CLAUDE.md). They apply to people and Claude sessions.
