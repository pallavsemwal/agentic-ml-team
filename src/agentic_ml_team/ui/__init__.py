"""The dashboard (``mlteam ui``): a FastAPI backend, and the React app in ``frontend/``.

- ``server`` puts them together and guards them: this computer only, with the key of this start.
- ``reads`` has every GET, on a connection that Postgres keeps from writing. ``views`` (a run),
  ``try_view`` (one try) and ``history`` (a dataset) turn what ``queries`` finds into the replies,
  with ``judgements``, ``rounds``, ``sequence``, ``explain``, ``live``, ``charts`` and
  ``code_view``.
- ``writes`` has every POST: the user's answers to requests, which are operator commands like those
  of the CLI (D-006), and the commands that it hands to ``launcher``.
- ``build`` builds the app when its source has changed.

Reads and writes are two routers, so that one can be served without the other.
"""
