"""``mlteam run`` through the supervisor graph, with scripted Claude and OpenAI replies."""

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import Engine, text
from typer.testing import CliRunner, Result

from agentic_ml_team import execution, graph
from agentic_ml_team.cli import app
from agentic_ml_team.spec import ModelSpec
from fake_claude import FakeClaude, Reply
from fake_openai import FakeOpenAi, OpenAiReply

pytestmark = pytest.mark.slow  # uses Postgres

Freeze = Callable[[Path, str], None]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    # Mostly 1, so the most frequent value scores well.
    path = tmp_path / "titanic.parquet"
    survived = [1, 1, 1, 0] * 5
    table = pa.table(
        {"age": list(range(20)), "fare": [None] * 3 + [1.5] * 17, "survived": survived}
    )
    pq.write_table(table, path)
    return path


@pytest.fixture
def frozen(data: Path, freeze: Freeze) -> Path:
    freeze(data, "survived")
    return data


def mlteam(*args: str) -> Result:
    return CliRunner().invoke(app, args)


def mlteam_run(data: Path, *extra: str) -> Result:
    return mlteam("run", "--data", str(data), "--brief", "Predict survival", *extra)


def row(db: Engine) -> dict[str, Any]:
    with db.connect() as connection:
        return dict(connection.execute(text("SELECT * FROM runs")).mappings().one())


def query(db: Engine, sql: str) -> list[Any]:
    with db.connect() as connection:
        return [tuple(found) for found in connection.execute(text(sql))]


def spec(db: Engine) -> ModelSpec:
    run = row(db)
    with graph._checkpointer(os.environ["MLTEAM_DATABASE_URL"]) as saver:
        assert isinstance(saver, PostgresSaver)
        config = {"configurable": {"thread_id": f"{run['id']}/attempt-{run['attempt']}"}}
        checkpoint = saver.get_tuple(config)  # type: ignore[arg-type]
    assert checkpoint is not None
    return ModelSpec.model_validate(checkpoint.checkpoint["channel_values"]["spec"])


def test_steps_run_in_order_and_end_with_a_validation_score(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    findings = [{"what": "fare has missing values", "evidence": "3 of 12 training rows"}]
    claude.script("detect", Reply({"summary": "Ages and fares.", "findings": findings}))

    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == ["detect", "baseline"]
    [(value,)] = query(db, "SELECT value FROM scores WHERE split = 'validation'")
    assert f"Validation: accuracy {value:.6g}" in result.output
    assert value == 0.75
    assert f"Validation: accuracy {value:.6g}" in mlteam("status", row(db)["run_key"]).output

    final = spec(db)
    assert final.problem.brief == "Predict survival"
    assert final.problem.target == "survived"
    assert [c.name for c in final.data.columns] == ["age", "fare", "survived"]
    assert final.data.training_rows == 12
    assert final.data.summary == "Ages and fares."
    assert [f.model_dump() for f in final.data.findings] == findings
    assert final.preprocessing.fitted_on == "training rows"
    assert (final.model.strategy, final.model.prediction) == ("most_frequent", 1)
    assert final.evaluation.metric == "accuracy"
    assert final.evaluation.validation_score == value
    assert [s.source for s in final.evidence.sources] == [
        "mlteam freeze",
        "data detective",
        "baseline builder",
    ]


def test_claude_sees_the_columns_but_no_values(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    assert mlteam_run(frozen).exit_code == 0

    [(_, detect), (_, baseline)] = claude.requests
    prompt = detect["messages"][0]["content"]
    prompt = prompt if isinstance(prompt, str) else prompt[0]["text"]
    assert "Predict survival" in prompt
    assert '"name": "fare"' in prompt
    assert '"missing": ' in prompt
    assert "1.5" not in json.dumps(detect)
    assert detect["model"] == baseline["model"] == "claude-sonnet-5-5"
    assert detect["output_config"]["format"]["type"] == "json_schema"


OPENAI_PRICES = {"openai:gpt-test": {"input": 2, "output": 10, "cache_write": 2.5}}


@pytest.fixture
def gpt(openai_api: FakeOpenAi, monkeypatch: pytest.MonkeyPatch) -> FakeOpenAi:
    """Both nodes use an OpenAI model."""
    monkeypatch.setenv("MLTEAM_DETECT_MODEL", "openai:gpt-test")
    monkeypatch.setenv("MLTEAM_BASELINE_MODEL", "openai:gpt-test")
    monkeypatch.setenv("MLTEAM_MODEL_PRICES", json.dumps(OPENAI_PRICES))
    return openai_api


def test_openai_sees_the_columns_but_no_values(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude, gpt: FakeOpenAi
) -> None:
    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert "Validation: accuracy 0.75" in result.output
    assert claude.nodes() == []
    [(_, detect), (_, baseline)] = gpt.requests
    prompt = detect["input"][0]["content"]
    prompt = prompt if isinstance(prompt, str) else prompt[0]["text"]
    assert "Predict survival" in prompt
    assert '"name": "fare"' in prompt
    assert '"missing": ' in prompt
    assert "1.5" not in json.dumps(detect)
    assert "1.5" not in json.dumps(baseline)
    assert detect["model"] == baseline["model"] == "gpt-test"
    assert detect["text"]["format"]["type"] == "json_schema"


def test_third_invalid_openai_output_fails_the_run(
    db: Engine, runs_root: Path, frozen: Path, gpt: FakeOpenAi
) -> None:
    gpt.script("baseline", *[Reply({"strategy": "mean", "reason": "x"})] * 3)

    assert mlteam_run(frozen).exit_code == 1

    assert gpt.nodes() == ["detect", "baseline", "baseline", "baseline"]
    run = row(db)
    assert run["status"] == "failed"
    assert run["status_reason"] == (
        "the baseline builder gave no valid reply in 3 tries: accuracy needs a predicted "
        "class: most_frequent"
    )
    last = gpt.requests[-1][1]["input"][0]["content"]
    assert "not accepted: accuracy needs a predicted class" in json.dumps(last)


@pytest.mark.parametrize("cap", ["run", "monthly"])
def test_openai_cost_counts_towards_the_caps(
    db: Engine,
    runs_root: Path,
    frozen: Path,
    gpt: FakeOpenAi,
    monkeypatch: pytest.MonkeyPatch,
    cap: str,
) -> None:
    monkeypatch.setenv("MLTEAM_RUN_CAP_USD" if cap == "run" else "MLTEAM_MONTH_CAP_USD", "3")
    gpt.script("detect", OpenAiReply(output_tokens=400_000))

    assert mlteam_run(frozen).exit_code == 1

    run = row(db)
    assert (run["status"], run["status_reason"]) == ("failed", f"reached the {cap} cap of $3.00")
    assert run["cost_usd"] == 4
    assert query(db, "SELECT kind, usd FROM costs") == [("llm", 4)]
    assert gpt.nodes() == ["detect"]


def test_openai_key_problems_name_the_setting(
    db: Engine,
    runs_root: Path,
    frozen: Path,
    gpt: FakeOpenAi,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)  # Away from any real .env, which could hold a key.
    monkeypatch.delenv("OPENAI_API_KEY")
    missing = mlteam_run(frozen)
    assert missing.exit_code == 1
    assert "OPENAI_API_KEY is not set" in missing.output
    assert query(db, "SELECT id FROM runs") == []

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-do-not-print")
    gpt.script("detect", OpenAiReply(status=401))
    refused = mlteam_run(frozen)
    assert refused.exit_code == 1
    assert "OpenAI refused the key" in refused.output
    assert "OPENAI_API_KEY" in refused.output
    assert "do-not-print" not in refused.output

    # With a good key, the same run carries on.
    assert mlteam_run(frozen).exit_code == 0


def test_each_node_can_use_its_own_provider(
    db: Engine,
    runs_root: Path,
    frozen: Path,
    claude: FakeClaude,
    gpt: FakeOpenAi,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLTEAM_DETECT_MODEL", "anthropic:claude-haiku-5-5")
    monkeypatch.setenv("MLTEAM_MODEL_PRICES", "{}")
    unpriced = mlteam_run(frozen)
    assert unpriced.exit_code == 1
    assert "unknown model openai:gpt-test" in unpriced.output
    assert "MLTEAM_MODEL_PRICES" in unpriced.output
    assert query(db, "SELECT id FROM runs") == []

    monkeypatch.setenv("MLTEAM_MODEL_PRICES", json.dumps(OPENAI_PRICES))
    assert mlteam_run(frozen).exit_code == 0
    assert [(node, body["model"]) for node, body in claude.requests] == [
        ("detect", "claude-haiku-5-5")
    ]
    assert [(node, body["model"]) for node, body in gpt.requests] == [("baseline", "gpt-test")]


@pytest.mark.parametrize(
    "bad",
    [
        Reply("not json"),
        Reply({"strategy": "mode", "reason": "x"}),
        Reply({"strategy": "mean", "reason": "accuracy cannot use it"}),
        Reply({"strategy": "most_frequent", "reason": " "}),
        Reply(DEFAULT_REPLY := {"strategy": "most_frequent", "reason": "x"}, stop_reason="refusal"),
        Reply(DEFAULT_REPLY, stop_reason="max_tokens"),
    ],
)
def test_invalid_output_is_retried_twice(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude, bad: Reply
) -> None:
    claude.script("baseline", bad, bad)

    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == ["detect", "baseline", "baseline", "baseline"]
    assert row(db)["status"] == "succeeded"


def test_third_invalid_output_fails_the_run(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    claude.script("baseline", *[Reply({"strategy": "mean", "reason": "x"})] * 3)

    result = mlteam_run(frozen)

    assert result.exit_code == 1
    assert claude.nodes() == ["detect", "baseline", "baseline", "baseline"]
    run = row(db)
    assert run["status"] == "failed"
    assert run["status_reason"] == (
        "the baseline builder gave no valid reply in 3 tries: accuracy needs a predicted "
        "class: most_frequent"
    )
    # The job was never submitted: its one attempt has no backend ID.
    assert query(db, "SELECT state, backend_id FROM attempts") == [("failed", None)]
    # The reason for each retry was given to Claude.
    last = claude.requests[-1][1]["messages"][0]["content"]
    assert "not accepted: accuracy needs a predicted class" in json.dumps(last)
    # A retry is a new attempt, which starts again from the first step.
    assert mlteam_run(frozen, "--retry").exit_code == 0
    assert claude.nodes()[4:] == ["detect", "baseline"]
    assert (row(db)["status"], row(db)["attempt"]) == ("succeeded", 2)


def start_run(data: Path, step: str) -> subprocess.Popen[str]:
    script = (
        "from agentic_ml_team import cli, execution\n"
        f"execution.PLACEHOLDER_STEP = ('python', '-u', '-c', {step!r})\n"
        "cli.app()"
    )
    return subprocess.Popen(
        [sys.executable, "-c", script, "run", "--data", str(data), "--brief", "b"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
    )


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 90
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.2)


def test_resuming_after_a_kill_repeats_no_step(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The job counts its starts in its output folder, which survives the kill.
    step = (
        "import time\n"
        "from pathlib import Path\n"
        "count = Path('/output/starts.txt')\n"
        "count.write_text(count.read_text() + 'x' if count.exists() else 'x')\n"
        "time.sleep(6)\n"
        "print('finished')\n" + execution.PLACEHOLDER_STEP[2]
    )
    process = start_run(frozen, step)
    try:
        wait_until(lambda: query(db, "SELECT status FROM runs") == [("running",)])
    finally:
        process.kill()
        process.wait()
    assert claude.nodes() == ["detect", "baseline"]
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-u", "-c", step))

    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == ["detect", "baseline"]
    run = row(db)
    assert (run["status"], run["attempt"]) == ("succeeded", 1)
    output = runs_root / str(run["id"]) / "outputs" / "attempt-1"
    assert (output / "starts.txt").read_text() == "x"
    assert "Validation: accuracy" in result.output
    assert spec(db).evaluation.validation_score is not None


def test_resuming_after_a_kill_during_a_step_repeats_only_that_step(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    claude.script("baseline", Reply(delay_s=30))
    process = start_run(frozen, execution.PLACEHOLDER_STEP[2])
    try:
        wait_until(lambda: claude.nodes() == ["detect", "baseline"])
    finally:
        process.kill()
        process.wait()

    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert claude.nodes() == ["detect", "baseline", "baseline"]


def test_unscored_run_is_scored_when_resumed(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_: Any, **__: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(graph, "score_run", interrupted)
        assert mlteam_run(frozen).exit_code == 130
    assert row(db)["status"] == "succeeded"
    assert "not scored yet" in mlteam("status", row(db)["run_key"]).output
    assert query(db, "SELECT count(*) FROM scores") == [(0,)]

    result = mlteam_run(frozen)

    assert result.exit_code == 0, result.output
    assert "Validation: accuracy" in result.output
    assert query(db, "SELECT count(*) FROM scores") == [(1,)]
    assert claude.nodes() == ["detect", "baseline"]


def test_racing_commands_drive_the_run_once(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    claude.script("detect", Reply(delay_s=3))
    racers = [start_run(frozen, execution.PLACEHOLDER_STEP[2]) for _ in range(3)]
    outputs = [racer.communicate(timeout=180)[0] for racer in racers]

    assert [racer.returncode for racer in racers] == [0] * 3, outputs
    assert claude.nodes() == ["detect", "baseline"]
    assert query(db, "SELECT count(*) FROM scores") == [(1,)]


def test_llm_cost_counts_towards_the_caps(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    # A million input tokens on Sonnet 5.5 cost $2.
    claude.script("detect", Reply(input_tokens=1_000_000))
    claude.script("baseline", Reply(input_tokens=500_000, output_tokens=100_000))

    result = mlteam_run(frozen, "--budget", "3")

    assert result.exit_code == 1
    run = row(db)
    assert (run["status"], run["status_reason"]) == ("failed", "reached the run cap of $3.00")
    assert run["cost_usd"] == 4
    assert query(db, "SELECT kind, usd FROM costs") == [("llm", 4)]
    assert query(db, "SELECT state, backend_id FROM attempts") == [("failed", None)]
    assert claude.nodes() == ["detect", "baseline"]


def test_cap_reached_by_the_first_call_stops_the_next(
    db: Engine, runs_root: Path, frozen: Path, claude: FakeClaude
) -> None:
    claude.script("detect", Reply(output_tokens=400_000))

    assert mlteam_run(frozen, "--budget", "3").exit_code == 1
    assert row(db)["status_reason"] == "reached the run cap of $3.00"
    assert claude.nodes() == ["detect"]


def test_models_are_configurable(
    db: Engine,
    runs_root: Path,
    frozen: Path,
    claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLTEAM_DETECT_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("MLTEAM_BASELINE_MODEL", "claude-opus-5-5")
    claude.script("baseline", Reply(input_tokens=100_000))

    assert mlteam_run(frozen).exit_code == 0
    assert [body["model"] for _, body in claude.requests] == ["claude-haiku-5-5", "claude-opus-5-5"]
    assert row(db)["cost_usd"] == Decimal("0.4")  # 100,000 input tokens at $4 a million

    monkeypatch.setenv("MLTEAM_BASELINE_MODEL", "gpt-5")
    refused = mlteam_run(frozen, "--seed", "1")
    assert refused.exit_code == 1
    assert "unknown model gpt-5" in refused.output
    assert len(query(db, "SELECT id FROM runs")) == 1


def test_package_that_fails_validation_fails_the_run(
    db: Engine, runs_root: Path, frozen: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = execution.PLACEHOLDER_STEP[2].replace(
        "predict.replace('PREDICTION', value)", "'raise SystemExit(\"no model\")'"
    )
    assert broken != execution.PLACEHOLDER_STEP[2]
    monkeypatch.setattr(execution, "PLACEHOLDER_STEP", ("python", "-c", broken))

    result = mlteam_run(frozen)

    assert result.exit_code == 1
    run = row(db)
    assert run["status"] == "failed"
    assert run["status_reason"] == "validation failed: the model package exited with code 1"
    assert query(db, "SELECT count(*) FROM scores") == [(0,)]
