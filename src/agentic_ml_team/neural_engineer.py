"""How the ML engineer builds a candidate embedding model: ``engineer.Task`` for retrieval.

A candidate is ``train.py``, ``encode.py`` and ``settings.json``. New numbers for the baseline's own
code need no agent. For anything else the agent may write ``train.py`` and nothing more.

**Scoring is fixed** (#187). ``encode.py`` says how texts are encoded when a candidate is scored, so
it is mlteam's own in every experiment. What the trained model brings along for that must be the
start model's too (``encoding_setup``). How a model is trained is free, its text length included.

**The sample** is some development questions with what answers them, in a small part of the corpus.
``train.py`` runs on it as in a fold, on the GPU and under mlteam's runner. Then the package encodes
other questions and some passages, and its vectors get the evaluator's own checks (contract v3).
Nothing is ranked or scored. The questions that are encoded are not among those it trained on.

The agent gets errors without the data's texts and IDs (``hide_texts``).
"""

import json
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar
from uuid import UUID

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from agentic_ml_team import engineer, neural, neural_brief, query_folds, retrieval_cv
from agentic_ml_team.cross_validation import hash_files
from agentic_ml_team.encoding_setup import setup_problem
from agentic_ml_team.engineer import (
    SETTINGS,
    BuildOptions,
    EngineerReply,
    NotBuildable,
    Trial,
    Work,
)
from agentic_ml_team.evaluator import EvaluationError, ScoringJobLost
from agentic_ml_team.execution import Executor, Tried
from agentic_ml_team.neural import NeuralTraining, RetrievalData
from agentic_ml_team.neural_changes import (
    NUMBERS,
    NeuralConfig,
    NeuralOtherChange,
    must_read,
    needs_code,
)
from agentic_ml_team.packages import PackageError
from agentic_ml_team.proposals import NeuralDraft
from agentic_ml_team.retrieval_cv import Encodes, Frozen
from agentic_ml_team.spec import ModelSpec
from agentic_ml_team.store import Build, Experiment, ProposalRecord, Run
from agentic_ml_team.worker import JobState, Limits

# What the agent may write.
CODE = ("train.py",)

# Enough passages to mine negatives from, and few enough to encode in seconds.
_PASSAGES = 2000
# What the package encodes.
_CHECKED_QUERIES = 20
_CHECKED_PASSAGES = 200


@dataclass(frozen=True)
class Sample:
    """What the code is tried on. ``data`` has only the training questions and their pairs."""

    data: RetrievalData
    checked: list[str]  # The texts of other questions.

    @property
    def training(self) -> list[str]:
        return list(self.data.queries.column("query_id").to_pylist())


def sample(development: pa.Table, corpus: pa.Table, queries: int) -> Sample:
    """About ``queries`` questions to train on, always the same ones, with every passage that is
    marked for them and others up to ``_PASSAGES``.
    """
    random = np.random.default_rng(0)
    order = random.permutation(development.num_rows)
    # Of very little data, at least one question is kept apart.
    count = min(queries, max(development.num_rows - _CHECKED_QUERIES, development.num_rows // 2, 1))
    chosen = development.take(pa.array(np.sort(order[:count])))
    checked = development.take(pa.array(np.sort(order[count : count + _CHECKED_QUERIES])))
    pairs = [
        {"query_id": query, "passage_id": passage, "relevance": label}
        for query, relevance in zip(
            chosen.column("query_id").to_pylist(), query_folds.labels(chosen).relevance, strict=True
        )
        for passage, label in relevance.items()
    ]
    marked = pc.is_in(
        corpus.column("passage_id"), pa.array(sorted({p["passage_id"] for p in pairs}), pa.string())
    ).to_numpy()
    others = random.permutation(np.flatnonzero(~marked))[: max(_PASSAGES - int(marked.sum()), 0)]
    rows = np.sort(np.concatenate([np.flatnonzero(marked), others]))
    return Sample(
        RetrievalData(
            chosen.select(["query_id", "text"]), pa.Table.from_pylist(pairs), corpus.take(rows)
        ),
        checked.column("text").to_pylist(),
    )


# What the agent sees of an error.

_WORD = re.compile(r"\w+")
_RUN = 4  # So many words in a row, as in one of the texts, are taken to be from it.
_LONG_ID = 4  # A shorter ID could be any number, such as a batch size.


def hide_texts(
    error: str, texts: Iterable[str], ids: Iterable[str], files: Mapping[str, str]
) -> str:
    """The error without IDs of the data and without anything that is quoted from its texts."""
    runs: set[tuple[str, ...]] = set()
    for text in texts:
        words = [word.lower() for word in _WORD.findall(text)]
        size = min(_RUN, len(words))
        if size > 1:  # A text of one word could be any word.
            runs.update(tuple(words[n : n + size]) for n in range(len(words) - size + 1))
    code = set(_WORD.findall(" ".join(files.values())))
    known = {name for name in ids if len(name) >= _LONG_ID} - code
    found = list(_WORD.finditer(error))
    words = [match[0].lower() for match in found]
    hidden = {n for n, match in enumerate(found) if match[0] in known}
    for size in range(2, _RUN + 1):
        for n in range(len(words) - size + 1):
            if tuple(words[n : n + size]) in runs:
                hidden.update(range(n, n + size))
    parts, end = [], 0
    for n, match in enumerate(found):
        if n in hidden:
            parts += [error[end : match.start()], "<hidden>"]
            end = match.end()
    return "".join([*parts, error[end:]])


# The task.


@dataclass(frozen=True)
class Embeddings:
    """Candidates that embed questions and passages. ``limits`` are those of a fit, whose time limit
    follows from the settings. ``data`` is the dataset's folder.
    """

    engine: Engine
    executor: Executor
    encoder: Encodes
    evaluation_dir: Path
    data: Path
    spec: ModelSpec
    limits: Limits
    options: BuildOptions

    fixed: ClassVar[tuple[str, ...]] = (SETTINGS, "encode.py")

    def champion(self, session: Session, run: Run, experiment_id: UUID) -> dict[str, str]:
        built = engineer.builds_of(session, experiment_id)
        if built and built[-1].package is not None:
            if (other := neural.encoder_problem(built[-1].files)) is not None:
                raise NotBuildable(f"nothing can build on this experiment: {other}")
            return dict(built[-1].files)
        files = retrieval_cv.baseline_files_of(session, run.id)
        if hash_files(files) != session.get_one(Experiment, experiment_id).config_hash:
            raise NotBuildable(
                "this is not the code the champion ran: mlteam's own fine-tune has changed since. "
                "Undo that, or make a new baseline"
            )
        return files

    def start(self, champion: dict[str, str], record: ProposalRecord) -> dict[str, str]:
        config = NeuralConfig.model_validate(record.config)
        return champion | {SETTINGS: json.dumps(config.settings)}

    def needs_agent(self, record: ProposalRecord, parent: Any, champion: Mapping[str, str]) -> bool:
        change = NeuralDraft.model_validate(record.draft).change
        if isinstance(change, NeuralOtherChange) or not needs_code(change, parent):
            return needs_code(change, parent)
        # Another number for what an agent built before: its code reads it already.
        before, after = (
            json.loads(f[SETTINGS]) for f in (champion, self.start(dict(champion), record))
        )
        new = must_read(before, after)
        read = engineer.names_in(champion["train.py"])
        return not new or any(name not in NUMBERS or name not in read for name in new)

    def check_reply(self, work: Work, code: Mapping[str, str]) -> Callable[[EngineerReply], None]:
        usual = engineer.check_reply(code, only=CODE, champion=work.champion)
        before, after = (json.loads(files[SETTINGS]) for files in (work.champion, work.start))
        needed = must_read(before, after)

        def check(reply: EngineerReply) -> None:
            usual(reply)
            read = engineer.names_in(reply.files[0].content)
            if unread := [name for name in needed if name not in read]:
                raise ValueError(
                    f"train.py never reads {' and '.join(unread)} from settings.json, which the "
                    "proposal sets. So the proposed change is not in the code"
                )

        return check

    def prompt(
        self,
        work: Work,
        code: Mapping[str, str],
        earlier: list[dict[str, str]],
        problem: str | None,
    ) -> str:
        facts = {
            "brief": self.spec.problem.brief,
            "proposal": {
                "hypothesis": work.draft.hypothesis,
                "change": work.draft.change.model_dump(),
            },
            "settings_json": json.loads(code[SETTINGS]),
            "earlier_builds_of_this_type": earlier,
        }
        return neural_brief.build_prompt(
            facts,
            engineer.listing(work.champion),
            engineer.listing(code),
            engineer.diff(work.champion, code),
            problem,
        )

    def attempt(self, work: Work, code: Build) -> Trial:
        frozen = Frozen.read(self.engine, self.evaluation_dir, work.run, self.data)
        settings = json.loads(code.files[SETTINGS])
        # Two full batches at least, so that a batch too big for the GPU fails here.
        queries = max(self.options.rows, 2 * settings["batch"])
        tried_on = sample(frozen.development, frozen.corpus.table, queries)
        most = max(self.options.timeout_s - neural.OVERHEAD_S, 1)
        settings["time_limit_s"] = limit = min(settings["time_limit_s"], most)
        files = neural.with_seed(code.files | {SETTINGS: json.dumps(settings)}, seed=0)
        folder = self.evaluation_dir / "work"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="build-", dir=folder, ignore_cleanup_errors=True
        ) as temporary:
            given = Path(temporary) / "data"
            neural.write_training_data(tried_on.data, tried_on.training, given)
            tried = self.executor.build(
                work.run.id,
                work.experiment.id,
                given,
                files,
                replace(self.limits, timeout_s=limit + neural.OVERHEAD_S),
                Build(files=code.files, diff=code.diff, summary=code.summary),
                training=NeuralTraining(settings, code.summary),
            )
        return self._judge(work, code, tried, tried_on, limit)

    def _judge(self, work: Work, code: Build, tried: Tried, tried_on: Sample, limit: int) -> Trial:
        corpus = tried_on.data.corpus
        texts = [
            *tried_on.data.queries.column("text").to_pylist(),
            *tried_on.checked,
            *corpus.column("text").to_pylist(),
        ]
        ids = [*tried_on.training, *corpus.column("passage_id").to_pylist()]

        def hide(error: str) -> str:
            return hide_texts(error, texts, ids, code.files)

        def safe(log: str) -> str:
            return engineer.last_error(log, code.files, hide)

        if tried.status.lost:
            return Trial(tried)
        if tried.status.state is not JobState.SUCCEEDED:
            report = neural.read_report(tried.output)
            stopped = report is not None and report.cut_off
            why = neural.fit_problem(tried.output, limit) if stopped else tried.status.reason
            return Trial(tried, problem=f"training {why}\n{safe(tried.log)}")
        problem = neural.fit_problem(tried.output, limit) or setup_problem(tried.output / "package")
        if problem is not None:
            return Trial(tried, problem=f"training {problem}")
        passages = corpus.column("text").to_pylist()[:_CHECKED_PASSAGES]
        # With questions too few to keep any apart, those that it trained on.
        checked = tried_on.checked or tried_on.data.queries.column("text").to_pylist()
        try:
            package = self._package(work, code, tried)
            started = time.monotonic()
            try:
                self.encoder.encode(
                    package, tried.output / "package", queries=checked, passages=passages
                )
            finally:
                seconds = time.monotonic() - started
                self.executor.count_gpu(work.run.id, tried.attempt_id, seconds)
        except ScoringJobLost:
            return Trial(tried)
        except PackageError as error:
            return Trial(tried, problem=f"packaging failed: {error.summary}")
        except EvaluationError as error:
            problem = f"encoding failed: {hide(str(error).splitlines()[0])}"
            return Trial(tried, problem=f"{problem}\n{safe(error.log)}" if error.log else problem)
        did = (
            f"trained on {len(tried_on.training)} questions and encoded {len(checked)} others "
            f"and {len(passages)} passages"
        )
        return Trial(tried, package, did=did)

    def _package(self, work: Work, code: Build, tried: Tried) -> str:
        """The encoder package, from mlteam's own ``encode.py`` alone. It gets each fold's model."""
        with tempfile.TemporaryDirectory(prefix="mlteam-encoder-") as folder:
            (Path(folder) / "encode.py").write_text(
                code.files["encode.py"], encoding="utf-8", newline="\n"
            )
            return self.executor.package(Path(folder), engineer.package_tag(work, tried))
