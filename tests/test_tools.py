"""Agents may never approve anything or score the sealed test set, so no tool may expose that."""

import ast
import functools
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from langchain_anthropic import ChatAnthropic
from pydantic import SecretStr
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from agentic_ml_team import approvals, cli, scoring, tools
from agentic_ml_team.approvals import Gate
from agentic_ml_team.cli import app
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.tools import ForbiddenTool, ToolRegistry
from fake_claude import FakeClaude

SOURCE = Path(__file__).parent.parent / "src" / "agentic_ml_team"


# A full run, end to end.


@pytest.fixture
def frozen(tmp_path: Path, freeze: Callable[[Path, str], None]) -> Path:
    path = tmp_path / "titanic.parquet"
    pq.write_table(pa.table({"age": list(range(20)), "survived": [1, 1, 1, 0] * 5}), path)
    freeze(path, "survived")
    return path


def test_a_full_run_leaves_no_approval_and_no_test_score(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    args = ("run", "--data", str(frozen), "--brief", "Predict survival")
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0, result.output
    with db.connect() as connection:
        [(run_id, run_key, status)] = connection.execute(
            text("SELECT id, run_key, status FROM runs")
        )
        splits = connection.execute(text("SELECT split FROM scores")).scalars().all()
        decisions = connection.execute(text("SELECT gate, verdict FROM decisions")).all()
    assert status == "succeeded"
    # The run was scored on validation, and only on validation.
    assert splits == ["validation"]
    # Nothing was approved, and nothing was even asked for.
    assert decisions == []
    assert approvals.waiting_request(db, run_id) is None
    assert "Waiting for your approval" not in CliRunner().invoke(app, ["status", run_key]).output
    # Claude was offered no tool that is not in the registry.
    registered = {tool.name for tool in tools.REGISTRY}
    offered = {t["name"] for _, body in claude.requests for t in body.get("tools", [])}
    assert offered <= registered


# The registry refuses tools that expose approving or the final test.


def run_command(*args: str) -> None:
    subprocess.run(["mlteam", *args], check=True)


def approve_by_command(run: str) -> None:
    subprocess.run(["mlteam", "approve", run], check=True)


def final_test_by_command(run: str) -> None:
    subprocess.run(["uv", "run", "mlteam", "final-test", run], check=True)


def calls_decide(engine: Engine, run_id: Any) -> None:
    approvals.decide(engine, run_id, approvals.Verdict.APPROVED, "agent")


def calls_the_cli_helper(run: str) -> None:
    cli._decide(run, approvals.Verdict.APPROVED)


def calls_score_test_set(**kwargs: Any) -> None:
    scoring.score_test_set(**kwargs)


def calls_the_cli_command(run: str) -> None:
    cli.final_test(run)


def calls_a_helper_that_approves(engine: Engine, run_id: Any) -> None:
    calls_decide(engine, run_id)


def decorated(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return wrapper


class Approver:
    def approve_it(self, engine: Engine, run_id: Any) -> None:
        approvals.decide(engine, run_id, approvals.Verdict.APPROVED, "agent")

    def __call__(self, run: str) -> None:
        cli.approve(run)


FORBIDDEN: dict[str, Callable[..., Any]] = {
    "mlteam approve": cli.approve,
    "mlteam final-test": cli.final_test,
    "mlteam reject, which decides like approve": cli.reject,
    "the function behind approve": approvals.decide,
    "the function behind final-test": scoring.score_test_set,
    "a function that calls decide": calls_decide,
    "a function that calls the CLI's helper": calls_the_cli_helper,
    "a function that calls score_test_set": calls_score_test_set,
    "a function that calls the final-test command": calls_the_cli_command,
    "a function two calls away from decide": calls_a_helper_that_approves,
    "a decorated decide": decorated(approvals.decide),
    "a decorated caller of score_test_set": decorated(calls_score_test_set),
    "a partial of decide": functools.partial(approvals.decide, verdict=approvals.Verdict.APPROVED),
    "a partial of score_test_set": functools.partial(
        scoring.score_test_set, evaluation_dir=Path("evaluation")
    ),
    "a lambda that approves": lambda run: cli.approve(run),
    "a bound method that approves": Approver().approve_it,
    "a callable object that approves": Approver(),
    "running mlteam approve": approve_by_command,
    "running mlteam final-test": final_test_by_command,
    "a partial that runs mlteam approve": functools.partial(run_command, "approve"),
    "a partial that runs mlteam final-test": functools.partial(
        subprocess.run, ["mlteam", "final-test", "run-1"]
    ),
}


@pytest.mark.parametrize("function", FORBIDDEN.values(), ids=FORBIDDEN.keys())
def test_registry_refuses_tools_that_expose_approve_or_final_test(
    function: Callable[..., Any],
) -> None:
    registry = ToolRegistry()

    with pytest.raises(ForbiddenTool, match="is refused"):
        registry.register("innocent_name", "Does something useful.", function)

    assert len(registry) == 0


@pytest.mark.parametrize(
    ("name", "description"),
    [
        ("approve", "Moves the run along."),
        ("approve_run", "Moves the run along."),
        ("final_test", "Checks the model."),
        ("final-test", "Checks the model."),
        ("check_model", "Runs the final test on the chosen model."),
        ("check_model", "Approve the request the run is waiting on."),
    ],
)
def test_registry_refuses_tools_named_or_described_as_approve_or_final_test(
    name: str, description: str
) -> None:
    def harmless() -> str:
        return "ok"

    with pytest.raises(ForbiddenTool, match="mentions approving or the final test"):
        ToolRegistry().register(name, description, harmless)


def describe_columns(table: str) -> str:
    """Report the columns of a table."""
    return f"columns of {table}"


def ask_for_approval(run_id: str, package: str) -> None:
    """Ask the user to open the test set. Asking is allowed; only the user approves."""
    approvals.require_approval(cli._engine(), UUID(run_id), Gate.OPEN_TEST_SET, package)


def test_registry_accepts_other_tools_and_gives_claude_only_those() -> None:
    registry = ToolRegistry()
    registry.register("describe_columns", "Report the columns of a table.", describe_columns)
    registry.register("ask_for_approval", "Ask the user to open the test set.", ask_for_approval)

    assert [tool.name for tool in registry] == ["describe_columns", "ask_for_approval"]
    chat = ChatAnthropic(model="claude-sonnet-5-5", api_key=SecretStr("unused"))
    bound = registry.bind(chat)
    offered = [t["name"] for t in bound.kwargs["tools"]]  # type: ignore[attr-defined]
    assert offered == ["describe_columns", "ask_for_approval"]


def test_registry_refuses_a_name_twice() -> None:
    registry = ToolRegistry()
    registry.register("describe_columns", "Report the columns.", describe_columns)

    with pytest.raises(MlteamError, match="already registered"):
        registry.register("describe_columns", "Report them again.", describe_columns)


# Every agent tool goes through the registry.


TOOL_IMPORTS = ("langchain_core.tools", "langchain.tools", "langgraph.prebuilt")
TOOL_CALLS = {"bind_tools", "StructuredTool", "ToolNode", "create_react_agent"}


def test_only_the_registry_gives_agents_tools() -> None:
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        if path.name == "tools.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(TOOL_IMPORTS):
                found.append(f"{path.name}:{node.lineno} imports {node.module}")
            if isinstance(node, ast.Import):
                found += [
                    f"{path.name}:{node.lineno} imports {alias.name}"
                    for alias in node.names
                    if alias.name.startswith(TOOL_IMPORTS)
                ]
            if isinstance(node, ast.Attribute) and node.attr in TOOL_CALLS:
                found.append(f"{path.name}:{node.lineno} uses .{node.attr}")
            if isinstance(node, ast.Name) and node.id in TOOL_CALLS:
                found.append(f"{path.name}:{node.lineno} uses {node.id}")
    assert found == [], "agent tools must be registered in agentic_ml_team.tools"
