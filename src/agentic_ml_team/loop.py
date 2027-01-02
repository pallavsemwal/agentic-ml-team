"""The proposal loop: rounds that try to improve a run's champion (ADR 0008), checkpointed.

First, once, ``audit`` looks for columns that leak the target (``audit``), and each one that it
flags waits for the user at the drop-column gate. The acceptance rule cannot judge such a drop: the
score gets worse without a leak, so it would always say no. So if the user approves any, ``rescore``
scores the champion again without them, and that is the champion that the rounds start from. It is a
new starting point, like the baseline, and uses none of the campaign's proposals.

One round is a fixed path::

    begin -> diagnose -> propose -> lead -> build -> score -> decide -> critique -> begin ...

- ``begin``: the policy says whether there is another round.
- ``diagnose``: scripts find where the champion fails, and an agent reads their report. Once for
  each champion.
- ``propose``: two or three typed changes, each aimed at a finding.
- ``lead``: requests for approval are filed, then the lead picks from what the policy allows. If
  everything was a repeat, back to ``propose``. If only a request could let something run: ``wait``.
- ``build``: the ML engineer makes the package, tried on a sample.
- ``score``: the champion's folds with the first seed, and with the others only if that gained.
- ``decide``: ``acceptance`` rules, and that alone makes a champion.
- ``critique``: the critic gets the evidence, without the ruling. What it says changes nothing.

**Exploring.** A campaign on a retrieval run explores, unless MLTEAM_EXPLORE is off (``acceptance``,
``exploring``, ADR 0007). What runs in a round is then only a try: ``score`` has the first seeds,
and ``decide`` flags it and drops it only if it is clearly worse. ``lead`` can also nominate a live
try. Then the round goes on at ``score``, with fresh seeds, and ``decide`` applies the acceptance
rule. Once a limit of the campaign is reached, the lead may still nominate live tries, one a round,
before it ends (``closing``).

It is a graph of its own because the rule needs ``min_gain`` and the guards' limits, which come from
the noise of the dataset's baseline (``thresholds``) or from the user: first ``mlteam run``, then
``mlteam improve``.

**Criteria.** What the user sets cannot change from the campaign's start on, not even while it waits
for answers about the audit: by then its scores can be seen. The measured part is fixed when round 1
begins, since a drop makes ``rescore`` measure it again. From then on the campaign goes by the
criteria in its state, whatever is stored for the dataset later.

**The dataset's notebook** (#203). ``propose`` and ``lead`` get a digest of every campaign on the
same data (``digest``), and ``propose`` the recipe card (``recipe``) and where the model fails
(``slices``) too. Before the campaign's first proposals, ``propose`` looks once at why earlier tries
lost, for those that no one looked at (``reflection.look_back``). ``build`` ends with a check of
what the code changed beyond its idea (``diff_check``). ``critique`` ends with what became of the
proposal's prediction, and with the cause of a loss (``reflection``). That is so if the campaign
began with MLTEAM_NOTEBOOK_SCOPE at ``dataset``. It is fixed with the criteria, and a campaign from
before it goes on with its own run's notebook.

**Failed builds.** In a new campaign, an idea whose build failed may return only with a new method
(``proposals``). That is fixed with the criteria too: a campaign from before the rule lets the idea
return as it was.

**Counters.** The policy's counters are worked out from Postgres each time (``counters``). The graph
keeps only where the round is, so a resumed command cannot count anything twice.

**Failures** (planning doc 8.3). Code that fails leaves its idea untested, and the next round
starts. After a fault of the infrastructure the command stops, and repeating it goes on, so a broken
Docker cannot use up round after round. If scoring fails and the cause is not known, the campaign
pauses until the user says that they looked at it. A spend cap ends the campaign. The champion
stands in every case. A node without a valid reply after its retries stops the command, and
repeating it asks again.

**The sandbox.** Agents write code here, so ``drive`` refuses a backend without one before anything
is asked or spent (ADR 0011). The ML engineer refuses it as well.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, TypedDict
from uuid import UUID

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from agentic_ml_team import (
    acceptance,
    approvals,
    audit,
    baseline,
    campaigns,
    critic,
    cross_validation,
    diagnostician,
    diagnostics,
    diff_check,
    digest,
    engineer,
    exploring,
    graph,
    implementation,
    lead,
    neural,
    neural_engineer,
    notebook,
    policy,
    proposals,
    proposer,
    query_folds,
    records,
    reflection,
    retrieval_cv,
    reuse,
    slices,
    thresholds,
)
from agentic_ml_team.config import ConfigError, Settings
from agentic_ml_team.diagnostician import Diagnosis
from agentic_ml_team.errors import MlteamError
from agentic_ml_team.evaluator import EvaluationError, Evaluator
from agentic_ml_team.execution import Executor, FitError
from agentic_ml_team.frozen import development_folds, require_rules
from agentic_ml_team.llm import InvalidOutput, Llm, LlmAccess
from agentic_ml_team.metrics import LABELS, is_of_queries, mean_score
from agentic_ml_team.neural import NeuralTraining
from agentic_ml_team.neural_changes import NeuralConfig
from agentic_ml_team.noise import measure
from agentic_ml_team.policy import Action
from agentic_ml_team.proposals import DropColumns, GatedAction, Proposal, ProposalDraft
from agentic_ml_team.spec import DroppedColumn, ModelSpec, TrainingSettings
from agentic_ml_team.spend import CapError, Caps, GpuCapError, remaining
from agentic_ml_team.store import (
    AUDIT_STEPS,
    LOOP_STEPS,
    Champion,
    Experiment,
    JobSplit,
    LogicalJob,
    NotebookEntry,
    Outcome,
    ProposalRecord,
    Run,
    RunStatus,
    lock_run,
)
from agentic_ml_team.worker import Limits

NO_SANDBOX = (
    "mlteam improve needs Docker, and Docker is off. Agents write code in this step, and such code "
    "runs only in a sandbox (ADR 0011).\nStart Docker Desktop, set MLTEAM_WORKER_BACKEND=docker in "
    ".env and repeat the command. Nothing was asked of a model or spent"
)

# The criteria that no one changes once the first proposal could have been seen (ADR 0007).
_FIXED = (
    "accept_policy", "primary_metric", "screen_seeds", "family_alpha", "min_gain", "guard_metrics",
    "guard_t", "guard_hard_limits", "max_proposals", "no_progress_limit", "notebook_scope",
)  # fmt: skip

# What else decides them, until they are fixed.
_MEASURING = ("threshold_multiplier", "threshold_floor", "threshold_min_seeds")

# How a retrieval campaign explores, which is fixed with the criteria.
_EXPLORING = ("explore", "explore_margin")

# What a failed build needs before its idea may return. Campaigns from before this rule have no
# word on it, and keep theirs: the idea may return as it was.
_FAILED_BUILDS = {"failed_builds": "new_method"}

# The notebook step of a round that repeats ended. ``counters`` counts these entries.
_ROUND_ENDED = "end_round"

# The round of what comes before the first one.
_BEFORE = 0


class State(TypedDict, total=False):
    """Where the round is. Results are in Postgres, except the diagnosis, which is kept here too."""

    # What the user had set when the campaign began. Campaigns from before #135 have none.
    chosen: dict[str, Any]
    # With the measured part filled in. They count from round 1 on: before #135 they were set at the
    # start, from a baseline that could still have a leak.
    criteria: dict[str, Any]
    # The columns that the leakage audit flagged, and why.
    flagged: dict[str, str]
    round: int
    turn: int
    # The champion that ``diagnosis`` is about.
    champion: str
    diagnosis: dict[str, Any]
    pick: str
    # The pick is a live try that the lead nominated.
    nominated: bool
    # The campaign is over but for nominations. ``reason`` says why.
    closing: bool
    # The node that comes next, and why, if the campaign ends or pauses there.
    next: str
    reason: str


@dataclass(frozen=True)
class Models:
    diagnose: str
    propose: str
    lead: str
    engineer: str
    critique: str
    audit: str
    diff_check: str

    @classmethod
    def of(cls, settings: Settings) -> "Models":
        return cls(
            diagnose=settings.diagnose_model,
            propose=settings.propose_model,
            lead=settings.lead_model,
            engineer=settings.engineer_model,
            critique=settings.critique_model,
            audit=settings.audit_model or settings.critique_model,
            diff_check=settings.diff_check_model or settings.critique_model,
        )

    def check(self, access: LlmAccess) -> None:
        for model in vars(self).values():
            access.check(model)


@dataclass
class Team:
    """What the steps work with. Nothing here is checkpointed; only the state is."""

    engine: Engine
    executor: Executor
    evaluator: Evaluator
    caps: Caps
    llm: LlmAccess
    evaluation_dir: Path
    limits: Limits
    run_id: UUID
    data: Path
    settings: Settings
    diagnostics: diagnostics.Options
    # What a change of settings may choose from.
    options: baseline.Options
    # The user has looked at the experiment whose scoring failed for no known reason.
    reviewed: bool = False
    # What the user says the columns are, for the audit.
    descriptions: Mapping[str, str] = field(default_factory=dict)
    # For a retrieval run, whose champion is an embedding model.
    fine_tune: graph.FineTune | None = None
    # Tells the user how it is getting on.
    say: Callable[[str], None] = lambda message: None
    # Set by ``drive``.
    spec: ModelSpec = field(init=False)
    # The settings with every limit filled in. Before round 1 they are not final.
    resolved: Settings = field(init=False)
    judge: acceptance.Acceptance = field(init=False)
    n_folds: int = field(init=False)
    # The campaign goes by the whole notebook of its dataset. Set with the criteria.
    remembers: bool = field(init=False, default=False)
    # An idea whose build failed returns only with a new method. Set with the criteria.
    new_method: bool = field(init=False, default=False)
    # The command began at a pause after a fault: repeating it is what lets it go on.
    repeated: bool = field(init=False, default=False)

    @property
    def models(self) -> Models:
        return Models.of(self.settings)

    @property
    def policy_limits(self) -> policy.Limits:
        return policy.Limits.from_settings(self.settings)

    @property
    def build(self) -> engineer.BuildOptions:
        return engineer.BuildOptions.of(self.settings)

    @property
    def task(self) -> neural_engineer.Embeddings | None:
        """How candidates are built, if they are not models of a table."""
        if self.fine_tune is None:
            return None
        return neural_engineer.Embeddings(
            self.engine,
            self.executor,
            self.fine_tune.encoder,
            self.evaluation_dir,
            self.data,
            self.spec,
            self.fine_tune.limits,
            self.build,
        )

    def implementation(self, *, summarize: bool) -> str:
        def load(session: Session, run: Run, experiment_id: UUID) -> dict[str, str]:
            # A saved build is authoritative even when today's baseline code has changed.
            built = engineer.builds_of(session, experiment_id)
            if built and built[-1].package is not None:
                return dict(built[-1].files)
            if self.fine_tune is not None:
                return retrieval_cv.baseline_files_of(session, run.id)
            return engineer.champion_files(session, run, experiment_id, self.limits)

        return implementation.describe(
            self.engine,
            self.run_id,
            load,
            model=self.settings.manifest_model or self.models.engineer,
            llm=self.ask() if summarize else None,
            shared=self.remembers,
        )

    def ask(self) -> Llm:
        return Llm(
            self.engine,
            self.llm,
            lambda: self.executor.check_caps(self.run_id),
            lambda call: records.save_call(self.engine, call, self.llm.secrets),
        )

    @property
    def memory(self) -> digest.Memory | None:
        """How much of the dataset's notebook agents get, if the campaign goes by it."""
        return digest.Memory.of(self.settings) if self.remembers else None

    def queries(self, run: Run) -> slices.Queries | None:
        """What the slices are made from, for a retrieval run. Reading it takes a few seconds."""
        if self.fine_tune is None:
            return None
        return slices.Queries.load(self.engine, run, self.data, self.evaluation_dir)

    def where_it_fails(self) -> slices.Report | None:
        """Where the model fails, by slices of the queries. None for a model of a table."""
        with Session(self.engine, expire_on_commit=False) as session:
            run = session.get_one(Run, self.run_id)
            if (queries := self.queries(run)) is None:
                return None
            return slices.report(session, run, queries, slices.Limits.of(self.settings))

    @property
    def explores(self) -> bool:
        return self.judge.exploration is not None

    def price(self, config: proposals.AnyConfig) -> Decimal:
        """The most that building and scoring a configuration costs in compute. Calls to models are
        left out: they are charged as they come, and stop at the caps by themselves. For a try, that
        is without its nomination.
        """
        fits = self.n_folds * len(self.judge.stages()[-1])
        if isinstance(config, NeuralConfig):
            sample_s = min(config.time_limit_s + neural.OVERHEAD_S, self.build.timeout_s)
            return self.executor.price(fits * (config.time_limit_s + neural.OVERHEAD_S) + sample_s)
        fit_s = min(self.limits.timeout_s, config.time_limit_s + baseline.OVERHEAD_S)
        sample_s = min(config.time_limit_s, self.build.time_limit_s) + baseline.OVERHEAD_S
        sample_s = min(self.limits.timeout_s, self.build.timeout_s, sample_s)
        return self.executor.price(fits * fit_s + sample_s)

    def campaign(self, session: Session, round: int) -> policy.Campaign:
        first = self.judge.first_seeds()
        return counters(
            session, self.run_id, round, self.caps, self.n_folds, first, explores=self.explores
        )

    def tries(self, session: Session) -> list[exploring.Try]:
        """The live tries, if the campaign explores."""
        return exploring.live(session, self.run_id) if self.explores else []

    def exploration(self, session: Session) -> lead.Exploration | None:
        """What the lead needs to nominate one."""
        how = self.judge.exploration
        if how is None:
            return None
        tries = self.tries(session)
        # The dearest, as the lead sees one price for all of them.
        fit_s = max((one.parent.config.time_limit_s for one in tries), default=0)
        fits = self.n_folds * len(how.fresh_seeds)
        nomination = exploring.nomination(
            session,
            self.run_id,
            self.caps,
            n_folds=self.n_folds,
            fresh=how.fresh_seeds,
            first=self.judge.first_seeds(),
            cost_usd=self.executor.price(fits * (fit_s + neural.OVERHEAD_S)),
        )
        return lead.Exploration(tries, nomination, how.margin, len(self.judge.first_seeds()))


@dataclass(frozen=True)
class Stop:
    """Why the command is done: the campaign ended, or it waits for the user."""

    reason: str
    paused: bool


def counters(
    session: Session,
    run_id: UUID,
    round: int,
    caps: Caps,
    n_folds: int,
    first_seeds: tuple[int, ...],
    *,
    explores: bool = False,
) -> policy.Campaign:
    """Where the campaign stands, from what Postgres has: the experiments in the order they ran, the
    rounds that repeats ended, the refusals, the user's answers and the spend.

    If it ``explores``, the experiments count in the order they ended: a try may be nominated long
    after it ran, and only what came after a new champion is without progress.
    """
    run = session.get_one(Run, run_id)
    campaign = policy.Campaign(remaining_usd=remaining(session, run, caps))
    found = session.execute(
        select(ProposalRecord, Experiment)
        .join(Experiment, Experiment.id == ProposalRecord.experiment_id)
        .where(ProposalRecord.run_id == run_id)
        .order_by(Experiment.number)
    ).all()
    if explores:
        ended_at = _last_words(session, run_id)
        found = sorted(found, key=lambda row: ended_at.get(row[1].id, 0))
    for record, experiment in found:
        if explores and experiment.status == Outcome.EVALUATED:
            campaign = policy.after_try(campaign, proposals.as_proposal(session, record))
            continue
        if not policy.has_ended(experiment.status):
            continue
        seen = cross_validation.scored_seeds(session, experiment.id, n_folds)
        campaign = policy.after_experiment(
            campaign,
            proposals.as_proposal(session, record),
            experiment.status,
            score_seen=seen.issuperset(first_seeds),
        )
    # Written on the champion of the time, so those of a former one are from before the progress.
    ended = session.scalar(
        select(func.count())
        .select_from(NotebookEntry)
        .where(
            NotebookEntry.experiment_id == proposals.load_parent(session, run).experiment_id,
            NotebookEntry.step == _ROUND_ENDED,
        )
    )
    for _ in range(ended or 0):
        campaign = policy.after_refused_round(campaign)
    refused = proposals.refusals(session, run_id, round)
    standing = approvals.standing(session, run_id)
    return policy.Campaign(
        remaining_usd=campaign.remaining_usd,
        evaluated=campaign.evaluated,
        rounds_without_progress=campaign.rounds_without_progress,
        refusals_in_a_row=refused.in_a_row,
        refusals=refused.total,
        judged=campaign.judged,
        approved=standing.approved,
        request_waiting=standing.request_waiting,
    )


def _last_words(session: Session, run_id: UUID) -> dict[UUID, int]:
    """The last notebook entry on how each experiment of the run did. They count up with time."""
    rows = session.execute(
        select(NotebookEntry.experiment_id, func.max(NotebookEntry.id))
        .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
        .where(Experiment.run_id == run_id, NotebookEntry.step.in_(("build", "score", "decide")))
        .group_by(NotebookEntry.experiment_id)
    )
    return {experiment_id: last for experiment_id, last in rows}


def drive(team: Team, database_url: str, waiting: Callable[[], None]) -> Stop:
    """Run rounds until the campaign ends or waits for the user. A campaign that has ended stays so:
    ending is part of its rules.
    """
    if not team.executor.sandboxed:
        raise MlteamError(NO_SANDBOX)
    team.models.check(team.llm)
    with (
        graph._run_lock(team.engine, team.run_id, waiting),
        graph._checkpointer(database_url) as saver,
    ):
        run, found = _prepare(team, database_url)
        loop = _build(team, saver)
        config: Any = {
            "configurable": {"thread_id": f"{run.id}/attempt-{run.attempt}/loop"},
            "recursion_limit": 100_000,  # The policy ends the campaign, not LangGraph.
        }
        snapshot = loop.get_state(config)
        if snapshot.values and not snapshot.next:
            return Stop(snapshot.values["reason"], paused=False)
        chosen = _chosen(team, found.n_seeds)
        if snapshot.values:
            _require_same(snapshot.values, chosen)
        if snapshot.values and snapshot.values["round"] > _BEFORE:
            _go_by(team, snapshot.values["criteria"])
        else:
            _go_by_measured(team, run, found)
        # Only what the user could have seen: a failure in this command pauses it again.
        team.repeated = snapshot.next == ("hold",)
        team.reviewed = team.reviewed and team.repeated
        start = None if snapshot.values else {"chosen": chosen, "round": _BEFORE, "turn": 0}
        try:
            final = loop.invoke(start, config, durability="sync")
        except approvals.Paused as pause:
            return Stop(str(pause), paused=True)
        return Stop(final["reason"], paused=False)


def _prepare(team: Team, database_url: str) -> tuple[Run, cross_validation.Report]:
    """Refuse a run that cannot be improved, before a model is asked."""
    with Session(team.engine, expire_on_commit=False) as session:
        run = session.get_one(Run, team.run_id)
        if run.status != RunStatus.SUCCEEDED:
            raise MlteamError(
                f"only a run that succeeded can be improved; this one is {run.status}"
            )
        _check_kind(team, session, run)
        proposals.load_parent(session, run)  # Refuses a run without a trained champion.
        found = cross_validation.report(session, run.id)
        assert found is not None, "the run has a champion"
        # Later champions never have any: a candidate's first cut-off fit ends it.
        if found.cut_off:
            raise MlteamError(
                f"the time limit cut off {found.cut_off} of the baseline's {found.total} fits, so "
                "its score is not complete, and a candidate could gain just by finishing. Make a "
                "new baseline that finishes: raise MLTEAM_BASELINE_TIME_LIMIT_S (and "
                "MLTEAM_WORKER_TIMEOUT_S with it), then mlteam run. Nothing was asked of a model "
                "or spent"
            )
        # A run that reuses a baseline took none of the steps that made it.
        made_by = reuse.source_of(session, run)
    if team.fine_tune is not None:
        assert run.package is not None, "it was scored"
        team.evaluator.resolve(run.package)  # Every try is scored with it. Raises if it is gone.
    team.spec = graph.finished_spec(database_url, made_by)
    team.n_folds = found.n_folds
    if found.n_seeds != team.settings.cv_seeds:
        team.say(
            f"Seeds used: {found.n_seeds}, not the {team.settings.cv_seeds} of MLTEAM_CV_SEEDS: "
            "this run's baseline was scored with them"
        )
    if run.package is not None and run.package.startswith("local:"):
        team.say(
            "Note: this run's baseline was trained without Docker. Part of a gain or loss may come "
            "from that, not from the change"
        )
    return run, found


def _check_kind(team: Team, session: Session, run: Run) -> None:
    """Refuse data or metrics of another kind than the run's."""
    asked = query_folds.is_retrieval(require_rules(session, run.data_hash))
    if asked != (team.fine_tune is not None):
        kind = "the folder of its retrieval dataset" if asked else "its data file"
        raise MlteamError(f"--data is not what this run used: give {kind}")
    named = (team.settings.primary_metric, *team.settings.guard_metrics)
    if asked and (wrong := [metric for metric in named if not is_of_queries(metric)]):
        raise ConfigError(
            f"{', '.join(wrong)} cannot judge a retrieval run. Set "
            "MLTEAM_PRIMARY_METRIC=ndcg_at_10 and MLTEAM_GUARD_METRICS=recall_at_100"
        )


def _chosen(team: Team, n_seeds: int) -> dict[str, Any]:
    """What the user decides of the criteria, with what they leave to the measured noise unset."""
    names = {*_FIXED, *_MEASURING, *(() if team.fine_tune is None else _EXPLORING)}
    values = team.settings.model_dump(mode="json", include=names)
    return values | {"seeds": list(range(n_seeds))} | _FAILED_BUILDS


def _require_same(state: dict[str, Any], now: dict[str, Any]) -> None:
    """Refuse what the user changed since the campaign began. Stored thresholds may have moved."""
    begun = state["round"] > _BEFORE
    if "chosen" in state:
        before = {n: v for n, v in state["chosen"].items() if not (begun and n in _MEASURING)}
    else:
        # It kept only the criteria, which do not say if a limit was measured or set. Before round 1
        # none was used, so any may be set. After it, one that is set now must be the one in use.
        # Nor was there a choice of notebook then.
        before = {n: v for n, v in state["criteria"].items() if n != "notebook_scope"}
        if not begun or now["min_gain"] is None:
            before["min_gain"] = now["min_gain"]
        limits = before["guard_hard_limits"]
        if not begun or now["guard_hard_limits"].items() <= limits.items():
            before["guard_hard_limits"] = now["guard_hard_limits"]
    changed = [name for name in before if before[name] != now[name]]
    if changed:

        def shown(value: Any) -> str:
            return "not set" if value in (None, {}) else str(value)

        details = "; ".join(
            f"MLTEAM_{name.upper()} was {shown(before[name])} and is {shown(now[name])}"
            for name in changed
        )
        raise ConfigError(
            f"the criteria cannot change once a campaign has begun (ADR 0007): {details}. Undo that"
        )


def _go_by(team: Team, criteria: dict[str, Any]) -> None:
    """Judge by criteria that are fixed. All but the limits are as in the settings."""
    limits = {name: criteria[name] for name in ("min_gain", "guard_hard_limits")}
    team.resolved = team.settings.model_copy(update=limits)
    team.judge = acceptance.Acceptance.from_settings(team.resolved, tuple(criteria["seeds"]))
    # A campaign from before tries has no word on them, and goes on without.
    if criteria.get("explore"):
        team.judge = team.judge.exploring(criteria["explore_margin"])
    team.remembers = criteria.get("notebook_scope") == "dataset"
    team.new_method = criteria.items() >= _FAILED_BUILDS.items()


def _go_by_measured(team: Team, run: Run, found: cross_validation.Report) -> None:
    """Before round 1: refuse a campaign that would have no limits. Those of now may still change,
    and nothing is judged by them before ``_fix_criteria``.
    """
    if few := thresholds.too_few_seeds(team.settings, found.n_seeds, found.frozen_seeds):
        raise ConfigError(f"{few}. This command asked no model and spent nothing")
    rule = thresholds.NoiseRule.from_settings(team.settings)
    with Session(team.engine) as session, session.begin():
        # A baseline from before thresholds were stored has none yet.
        cross_validation.keep_thresholds(session, found, rule)
        measured = thresholds.stored(session, run.data_hash, rule)
        for line in thresholds.describe(team.settings, measured):
            team.say(line)
        team.resolved = thresholds.resolve(team.settings, measured)
    # Those of the baseline, so that every experiment of the run is paired with it.
    team.judge = acceptance.Acceptance.from_settings(team.resolved, tuple(range(found.n_seeds)))


def _fix_criteria(team: Team, state: State) -> dict[str, Any]:
    """Fix the criteria, write them in the notebook and go by them from now on. If the command was
    stopped right after that, they are those that it wrote.
    """
    with Session(team.engine) as session, session.begin():
        run = lock_run(session, team.run_id)
        champion = session.get_one(Experiment, proposals.load_parent(session, run).experiment_id)
        written = session.scalar(
            select(NotebookEntry.details).where(
                NotebookEntry.experiment_id == champion.id, NotebookEntry.step == "begin"
            )
        )
        if written is not None:
            # Before #135 the entry had only text, of the criteria that the state had.
            criteria: dict[str, Any] = written.get("criteria") or state["criteria"]
        else:
            rule = thresholds.NoiseRule.from_settings(team.settings)
            if champion.parent_id is not None:
                # As when it became the champion, unless that was before #135 or another run has
                # replaced them since.
                cross_validation.replace_thresholds(session, champion, rule)
            measured = thresholds.stored(session, run.data_hash, rule)
            settings = thresholds.resolve(team.settings, measured)
            criteria = settings.model_dump(mode="json", include=set(_FIXED))
            criteria |= {"seeds": list(team.judge.seeds)}
            if "notebook_scope" not in state.get("chosen", {}):
                criteria["notebook_scope"] = "run"  # It began before there was a choice.
            if "failed_builds" in state.get("chosen", {}):
                criteria |= _FAILED_BUILDS
            if team.fine_tune is not None:
                margin = settings.explore_margin
                margin = settings.min_gain if margin is None else margin
                criteria |= {"explore": settings.explore, "explore_margin": margin}
            fixed = ", ".join(f"{name} {value}" for name, value in criteria.items())
            notebook.record(
                session,
                champion.id,
                notebook.EntryKind.DECISION,
                "begin",
                f"The criteria are fixed: {fixed}",
                details={"criteria": criteria},
            )
            if champion.parent_id is not None:
                team.say("Without what may leak, the limits are:")
                for line in thresholds.describe(team.settings, measured):
                    team.say(f"  {line}")
    _go_by(team, criteria)
    return criteria


def _build(team: Team, saver: PostgresSaver) -> Any:
    builder: StateGraph[State] = StateGraph(State)
    steps: dict[str, Callable[[Team, State], State]] = {
        "audit": _audit,
        "rescore": _rescore,
        "diagnose": _diagnose,
        "propose": _propose,
        "lead": _lead,
        "build": _build_candidate,
        "score": _score,
        "decide": _decide,
        "critique": _critique,
    }
    # Where each step can lead. Every step that spends can also end the campaign, at a cap.
    leads_to = {
        "audit": ["settle", "begin", "end"],
        "settle": ["rescore", "begin"],
        "rescore": ["begin", "end"],
        "begin": ["diagnose", "lead", "wait", "end"],
        "diagnose": ["propose", "end"],
        "propose": ["lead", "begin", "end"],
        "lead": ["build", "score", "propose", "begin", "wait", "end"],
        "build": ["score", "lead", "begin", "hold", "end"],
        "score": ["decide", "begin", "hold", "end"],
        "decide": ["critique"],
        "critique": ["begin", "end"],
    }
    for name in (*AUDIT_STEPS, *LOOP_STEPS):
        builder.add_node(name, _recorded(team, name, steps[name]))
    # Not steps: they do no work, so waiting there is not a step that failed.
    builder.add_node("settle", lambda state: _settle(team, state))
    builder.add_node("begin", lambda state: _begin(team, state))
    builder.add_node("wait", lambda state: _wait(team, state))
    builder.add_node("hold", lambda state: _hold(team, state))
    builder.add_node("end", lambda state: _end(team, state))
    builder.add_edge(START, "audit")
    for name, targets in leads_to.items():
        builder.add_conditional_edges(name, lambda state: state["next"], targets)
    builder.add_edge("wait", "lead")
    builder.add_edge("hold", "begin")
    builder.add_edge("end", END)
    return builder.compile(checkpointer=saver)


def _recorded(team: Team, name: str, step: Callable[[Team, State], State]) -> Any:
    """The step as a graph node, which records when it ran and how it ended."""

    def run(state: State) -> State:
        try:
            with records.step(team.engine, team.run_id, name, state["round"]):
                return step(team, state)
        except CapError as error:
            return _stop(str(error))
        except GpuCapError as error:
            # The step runs again after the pause, and its experiment goes on where it was.
            raise approvals.Paused(str(error)) from error

    return run


def _stop(reason: str) -> State:
    return {"next": "end", "reason": reason}


# Before the first round.


def _audit(team: Team, state: State) -> State:
    """Look for columns that leak the target, and ask the user about each one that is flagged."""
    if team.fine_tune is not None:
        team.say("Leakage audit: not needed, as retrieval data has no columns to leak")
        return {"next": "begin", "flagged": {}}
    with Session(team.engine, expire_on_commit=False) as session:
        run = session.get_one(Run, team.run_id)
        champion = proposals.load_parent(session, run).experiment_id
        done = session.scalar(
            select(NotebookEntry.details).where(
                NotebookEntry.experiment_id == champion, NotebookEntry.step == "audit"
            )
        )
        if done is None:
            evidence = diagnostics.load(session, run, team.data)
            rules = require_rules(session, run.data_hash)
    if done is not None:  # The command stopped right after it.
        flagged: dict[str, str] = done["flagged"]
        return {"next": "settle" if flagged else "begin", "flagged": flagged}
    columns = evidence.features.column_names
    if unknown := sorted(set(team.descriptions) - {c.name for c in team.spec.data.columns}):
        raise MlteamError(f"--descriptions names what is not a column: {', '.join(unknown)}")
    team.say(f"Leakage audit: {len(columns)} columns, each scored alone and then reviewed")
    folds = development_folds(team.evaluation_dir, rules)
    options = audit.Options.from_settings(team.settings)
    found = audit.run_node(
        team.ask(),
        team.models.audit,
        run_id=team.run_id,
        brief=run.brief,
        target=rules.target,
        found=audit.scan(evidence, folds.fold, options, team.descriptions),
    )
    flagged = found.flagged
    unclear = [a.column for a in found.answers if a.known_at_prediction == "cannot_tell"]
    said = f"The leakage audit flagged {', '.join(flagged) or 'no column'}, of {len(columns)}"
    if unclear:
        said += f". The auditor could not tell for {', '.join(unclear)}"
    with Session(team.engine) as session, session.begin():
        lock_run(session, team.run_id)
        details = found.model_dump(mode="json") | {"flagged": flagged}
        kind = notebook.EntryKind.RESULT
        notebook.record(session, champion, kind, "audit", said, details=details)
        for column, why in flagged.items():
            approvals.audited_drop(session, team.run_id, column, why)
    team.say(f"  {said}")
    for column, why in flagged.items():
        team.say(f"    {column}: {why}")
    return {"next": "settle" if flagged else "begin", "flagged": flagged}


def _approved_drops(team: Team, state: State) -> list[str]:
    """The flagged columns that the user agreed to drop. Pauses while any has no answer."""
    with Session(team.engine) as session, session.begin():
        verdicts = {
            column: approvals.audited_drop(session, team.run_id, column, why).verdict
            for column, why in state["flagged"].items()
        }
    if waiting := [column for column, verdict in verdicts.items() if verdict is None]:
        raise approvals.Paused(
            f"the leakage audit flagged {', '.join(waiting)}. Approve to drop a column, or reject "
            "to keep it. After your answer, repeat the command"
        )
    return [name for name, verdict in verdicts.items() if verdict == approvals.Verdict.APPROVED]


def _settle(team: Team, state: State) -> State:
    return {"next": "rescore" if _approved_drops(team, state) else "begin"}


def _rescore(team: Team, state: State) -> State:
    """Score the champion without the leaks, on all its folds and seeds, and make that the champion.

    It goes the way of a proposal, of round 0, so that all that works on a champion works on it.
    Whatever fails here stops the command, and repeating it goes on: the rounds must not start from
    a champion with a leak that the user wanted gone.
    """
    with Session(team.engine) as session:
        latest = session.scalar(
            select(ProposalRecord)
            .where(ProposalRecord.run_id == team.run_id, ProposalRecord.round == _BEFORE)
            .order_by(ProposalRecord.turn.desc())
            .limit(1)
        )
        experiment = None
        if latest is not None and latest.experiment_id is not None:
            experiment = session.get_one(Experiment, latest.experiment_id)
        if experiment is not None and session.scalar(
            select(Champion.number).where(Champion.experiment_id == experiment.id)
        ):
            return {"next": "begin"}  # The command stopped right after it.
        failed = experiment is not None and policy.has_ended(experiment.status)
        turn = 1 if latest is None else latest.turn + failed
        built = experiment is not None and not failed and experiment.package is not None
        name = None if latest is None or failed else f"P{latest.number}"
    if name is None:
        dropped = _approved_drops(team, state)
        features = {c.name for c in team.spec.data.columns} - {team.spec.problem.target}
        with Session(team.engine) as session:
            run = session.get_one(Run, team.run_id)
            gone = {*proposals.load_parent(session, run).table.drop_columns, *dropped}
        if gone >= features:
            return _stop("no column is left once those that may leak the target are dropped")
        name = _record_drop(team, dropped, turn)
    if not built:
        team.say(f"Scoring the champion without what may leak ({name}), on a sample first...")
        made = engineer.run_node(
            team.engine,
            team.ask(),
            team.models.engineer,
            team.executor,
            team.evaluator,
            team.evaluation_dir,
            run_id=team.run_id,
            proposal=name,
            spec=team.spec,
            limits=team.limits,
            options=team.build,
            approved=frozenset({GatedAction.DROP_COLUMN}),
        )
        if made.package is None:
            with Session(team.engine) as session:
                why = session.get_one(Experiment, made.experiment_id).status_reason
            raise MlteamError(
                f"could not score the champion without what may leak: {why}. To try again, repeat "
                "the mlteam improve command"
            )
    scoring = _begin_scoring(team, name)
    experiment_id = scoring.candidate.experiment_id
    try:
        _score_folds(team, scoring, team.judge.seeds)
    except CapError as error:
        _end_untested(team, experiment_id, Outcome.STOPPED, str(error))
        raise
    except cross_validation.CutOff as error:
        _end_untested(team, experiment_id, Outcome.IMPLEMENTATION_FAILED, str(error))
        raise
    except (FitError, EvaluationError) as error:
        raise MlteamError(
            f"scoring the champion without what may leak stopped: {error}\nFinished folds are "
            "kept. To go on from this one, repeat the mlteam improve command"
        ) from error
    _crown(team, name)
    return {"next": "begin"}


def _record_drop(team: Team, columns: list[str], turn: int) -> str:
    names = ", ".join(columns)
    draft = ProposalDraft(
        hypothesis=f"Without {names}, which may leak the target, the score is one that new data "
        "can reach",
        change=DropColumns(type="drop_columns", columns=columns),
        competing_explanation="The score gets worse, as a leak no longer helps it.",
        explanation_kind="other",
        disproof="None: the user decided this, and no rule judges it.",
        finding_ids=[],
    )
    with Session(team.engine) as session, session.begin():
        rules = proposals.Rules(
            columns=frozenset(column.name for column in team.spec.data.columns),
            target=team.spec.problem.target,
            options=team.options,
        )
        [made] = proposals.record(
            session, team.run_id, [draft], round=_BEFORE, turn=turn, rules=rules, price=team.price
        )
    return made.id


def _crown(team: Team, name: str) -> None:
    """Make it the champion, by the user's approval and not by a ruling. It is evaluated and not
    accepted, as a baseline is. Its noise gives the dataset's thresholds from now on.
    """
    with Session(team.engine) as session, session.begin():
        run = lock_run(session, team.run_id)
        record = proposals.find(session, run.id, name)
        assert record.experiment_id is not None
        if proposals.load_parent(session, run).experiment_id != record.parent_id:
            raise MlteamError(f"{name} changed an experiment that is no longer the champion")
        number = _champion_number(session, record.parent_id)
        losses = {
            experiment_id: measure(
                cross_validation.loss_table(
                    session, experiment_id, team.judge.primary_metric, team.judge.seeds
                )[1]
            ).mean
            for experiment_id in (record.parent_id, record.experiment_id)
        }
        experiment = session.get_one(Experiment, record.experiment_id)
        experiment.status, experiment.status_reason = Outcome.EVALUATED, None
        notebook.record(
            session,
            experiment.id,
            notebook.EntryKind.RESULT,
            "rescore",
            f"Cross-validated {_loss_name(team)} {losses[experiment.id]:.4f} without the columns "
            f"that may leak, against {losses[record.parent_id]:.4f} with them",
            status=Outcome.EVALUATED,
        )
        session.add(Champion(run_id=run.id, number=number + 1, experiment_id=experiment.id))
        rule = thresholds.NoiseRule.from_settings(team.settings)
        cross_validation.replace_thresholds(session, experiment, rule)
        dropped = ", ".join(record.draft["change"]["columns"])
        text = (
            f"Champion {number + 1}: champion {number} without {dropped}. The user approved the "
            "drop, so no rule had to judge it"
        )
        notebook.record(session, experiment.id, notebook.EntryKind.DECISION, "rescore", text)
    team.say(f"  {text}")


def _loss_name(team: Team) -> str:
    metric = team.judge.primary_metric
    return "error rate" if metric == "accuracy" else metric.replace("_", " ")


# The steps of a round.


def _begin(team: Team, state: State) -> State:
    number = state["round"] + 1
    with Session(team.engine) as session:
        step = policy.before_round(team.campaign(session, number), team.policy_limits)
        closing = step.action == Action.STOP and bool(team.tries(session))
    if step.action == Action.CONTINUE or closing:
        try:  # Before models are asked for ideas that could not be tried.
            team.executor.check_gpu_hours(team.run_id)
        except GpuCapError as error:
            raise approvals.Paused(str(error)) from error
    after: State = {
        "round": number, "turn": 1, "reason": step.reason, "nominated": False, "closing": closing,
    }  # fmt: skip
    if number == 1:
        after["criteria"] = _fix_criteria(team, state)
    if closing:
        team.say(f"Round {number}: {step.reason}, so only a live try can still be nominated")
        return after | {"next": "lead"}
    if step.action == Action.CONTINUE:
        team.say(f"Round {number}")
        return after | {"next": "diagnose"}
    return after | {"next": "wait" if step.action == Action.PAUSE else "end"}


def _diagnose(team: Team, state: State) -> State:
    with Session(team.engine, expire_on_commit=False) as session:
        run = session.get_one(Run, team.run_id)
        champion = str(proposals.load_parent(session, run).experiment_id)
    if state.get("champion") == champion:
        team.say("  Diagnosis: as before, since the champion is the same")
        return {"next": "propose"}

    def save(experiment_id: UUID, summary: str, details: dict[str, Any]) -> None:
        with Session(team.engine) as session, session.begin():
            kind = notebook.EntryKind.RESULT
            notebook.record(session, experiment_id, kind, "diagnose", summary, details=details)

    diagnosis = diagnostician.run_node(
        team.engine,
        team.ask(),
        team.models.diagnose,
        run=run,
        data=team.data,
        options=team.diagnostics,
        save=save,
        evaluation_dir=team.evaluation_dir,
    )
    team.say(f"  Diagnosis: {diagnosis.summary}")
    for failure in diagnosis.failures:
        found = failure.evidence
        team.say(f"    {found.id}, {found.where}: {failure.likely_cause}")
    return {"next": "propose", "champion": champion, "diagnosis": diagnosis.model_dump(mode="json")}


def _propose(team: Team, state: State) -> State:
    if _has_ended(team, state["round"]):  # The command stopped right after it.
        return {"next": "begin"}
    if (state["round"], state["turn"]) == (1, 1):
        _look_back(team)
    with Session(team.engine) as session:
        tries = team.tries(session)
    try:
        made = proposer.run_node(
            team.engine,
            team.ask(),
            team.models.propose,
            run_id=team.run_id,
            round=state["round"],
            turn=state["turn"],
            diagnosis=Diagnosis.model_validate(state["diagnosis"]),
            columns=team.spec.data.columns,
            options=team.options,
            size=proposer.Size.from_settings(team.settings),
            price=team.price,
            tries=tries,
            memory=team.memory,
            new_method=team.new_method,
            slices=team.where_it_fails,
            implementation=lambda: team.implementation(summarize=True),
        )
    except InvalidOutput as error:  # Every retry is used up. The next round may do better.
        return _end_round(team, state, str(error))
    lines = []
    with Session(team.engine) as session:
        for proposal in made:
            record = proposals.find(session, team.run_id, proposal.id)
            refused = "" if proposal.repeats is None else f" Refused: it repeats {proposal.repeats}"
            base = exploring.base_name(session, record)
            kind = record.type if base is None else f"{record.type}, on top of {base}"
            lines.append(f"{proposal.id} ({kind}): {record.hypothesis}{refused}")
    for line in lines:
        team.say(f"  {line}")
    if lines:
        asked = "" if state["turn"] == 1 else f", asked {state['turn']} times"
        _note(
            team,
            notebook.EntryKind.RESULT,
            "propose",
            "\n".join([f"Round {state['round']}{asked}: {len(made)} proposals", *lines]),
        )
    return {"next": "lead"}


def _lead(team: Team, state: State) -> State:
    with Session(team.engine) as session, session.begin():
        approvals.apply_top_up(session, team.run_id)
        # Once the campaign is closing, nothing more runs but nominations.
        closing = state.get("closing", False)
        offered = [] if closing else _offered(session, team.run_id, state["round"], state["turn"])
        exploration = team.exploration(session)
        reviewed = policy.review(
            offered, team.campaign(session, state["round"]), team.policy_limits
        )
        approvals.request_approvals(session, team.run_id, reviewed)

    def campaign() -> policy.Campaign:
        with Session(team.engine) as session:
            return team.campaign(session, state["round"])

    # Without one, the policy paused before the first diagnosis of this campaign.
    diagnosis = state.get("diagnosis")
    choice = lead.run_node(
        team.engine,
        team.ask(),
        team.models.lead,
        run_id=team.run_id,
        round=state["round"],
        proposed=offered,
        diagnosis=None if diagnosis is None else Diagnosis.model_validate(diagnosis),
        campaign=campaign,
        limits=team.policy_limits,
        exploration=exploration,
        memory=team.memory,
        implementation=lambda: team.implementation(summarize=False),
    )
    step = choice.step
    if choice.nominated is not None:
        assert choice.lead is not None
        team.say(f"  Lead: nominates {choice.nominated} for champion. {choice.lead.reason}")
        return {
            "reason": step.reason, "next": "score", "pick": choice.nominated, "nominated": True,
        }  # fmt: skip
    if choice.lead is not None and choice.shadow is not None:
        differs = "differs" if choice.disagree else "agrees"
        team.say(
            f"  Lead: {choice.lead.proposal_id or 'stop'}. {choice.lead.reason}\n"
            f"  Shadow rule: {choice.shadow.proposal_id}, which {differs}"
        )
    after: State = {"reason": step.reason}
    if closing and step.action == Action.STOP:
        why = f"{state['reason']}, and no live try was nominated"
        return after | {"next": "end", "reason": why}
    match step.action:
        case Action.CONTINUE:
            assert choice.proposal is not None
            return after | {"next": "build", "pick": choice.proposal.id}
        case Action.PROPOSE_AGAIN:
            team.say(f"  {step.reason}: asking for others")
            return after | {"next": "propose", "turn": state["turn"] + 1}
        case Action.END_ROUND:
            return after | _end_round(team, state, step.reason)
        case Action.PAUSE:
            return after | {"next": "wait"}
        case Action.STOP:
            return after | {"next": "end"}


def _ended(round: int) -> str:
    return f"Round {round} ended without an experiment: "


def _has_ended(team: Team, round: int) -> bool:
    with Session(team.engine) as session:
        found = session.scalar(
            select(NotebookEntry.id)
            .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
            .where(
                Experiment.run_id == team.run_id,
                NotebookEntry.step == _ROUND_ENDED,
                NotebookEntry.summary.startswith(_ended(round)),
            )
            .limit(1)
        )
    return found is not None


def _end_round(team: Team, state: State, why: str) -> State:
    """Go on to the next round. This one made no progress, and ``counters`` counts the entry."""
    text = f"{_ended(state['round'])}{why}"
    _note(team, notebook.EntryKind.DECISION, _ROUND_ENDED, text)
    team.say(f"  {text}")
    return {"next": "begin"}


def _offered(session: Session, run_id: UUID, round: int, turn: int) -> list[Proposal]:
    """What the lead gets: this turn's proposals, and earlier ones that still stand. One that the
    user said no to comes up only in its own turn, so that the lead and the policy can see why.
    """
    new = proposals.recorded(session, run_id, round=round, turn=turn)
    left_out = {proposal.id for proposal in new} | approvals.declined(session, run_id)
    earlier = [p for p in proposals.still_open(session, run_id) if p.id not in left_out]
    return [*earlier, *new]


def _build_candidate(team: Team, state: State) -> State:
    pick = state["pick"]
    with Session(team.engine) as session:
        campaign = team.campaign(session, state["round"])
        if proposals.find(session, team.run_id, pick).experiment_id is None:
            offered = _offered(session, team.run_id, state["round"], state["turn"])
            try:
                policy.check_pick(pick, offered, campaign, team.policy_limits)
            except policy.PickRefused as error:
                # Something changed since, for example another run used up the month's budget.
                team.say(f"  {error}. The lead picks again")
                return {"next": "lead"}
    team.say(f"  Building {pick}, on a sample first...")
    made = engineer.run_node(
        team.engine,
        team.ask(),
        team.models.engineer,
        team.executor,
        team.evaluator,
        team.evaluation_dir,
        run_id=team.run_id,
        proposal=pick,
        spec=team.spec,
        limits=team.limits,
        options=team.build,
        approved=frozenset(action for name, action in campaign.approved if name == pick),
        task=team.task,
        check_model=team.models.diff_check if team.remembers else None,
    )
    if made.package is not None:
        with Session(team.engine) as session:
            checked = session.scalar(
                select(NotebookEntry.summary).where(
                    NotebookEntry.experiment_id == made.experiment_id,
                    NotebookEntry.step == diff_check.STEP,
                )
            )
        if checked is not None:
            team.say(f"  {checked}")
        team.say(f"  {pick} works on the sample")
        return {"next": "score"}
    with Session(team.engine) as session, session.begin():
        why = session.get_one(Experiment, made.experiment_id).status_reason
        if team.remembers:
            text = f"It is {notebook.meaning(made.status, why)}"
            run = session.get_one(Run, team.run_id)
            reflection.record_untested(session, run, made.experiment_id, text)
    reason = f"{pick} is {notebook.meaning(made.status, why)}. {why}"
    team.say(f"  {reason}")
    match made.status:
        case Outcome.INFRASTRUCTURE_FAILED | Outcome.UNDETERMINED:
            return {"next": "hold", "reason": reason}
        case Outcome.STOPPED:
            return _stop(reason)
        case _:
            return {"next": "begin", "reason": reason}


@dataclass(frozen=True)
class _Scoring:
    """What a candidate is scored with."""

    run: Run
    record: ProposalRecord
    candidate: engineer.Candidate
    training: TrainingSettings | NeuralTraining


def _begin_scoring(team: Team, name: str) -> _Scoring:
    with Session(team.engine, expire_on_commit=False) as session, session.begin():
        run = lock_run(session, team.run_id)
        record = proposals.find(session, run.id, name)
        assert record.experiment_id is not None
        candidate = engineer.built(session, record.experiment_id)
        experiment = session.get_one(Experiment, record.experiment_id)
        experiment.status = Outcome.RUNNING
        experiment.code_commit = cross_validation.code_commit()
        config = proposals.read_config(record.config)
    why = f"{name}: {record.hypothesis}"
    if isinstance(config, NeuralConfig):
        return _Scoring(run, record, candidate, NeuralTraining(config.settings, why))
    training = TrainingSettings(
        preset=config.preset,
        time_limit_s=config.time_limit_s,
        drop_columns=[
            DroppedColumn(name=name, reason="in the proposal or its champion")
            for name in config.drop_columns
        ],
        reason=why,
    )
    return _Scoring(run, record, candidate, training)


def _score_folds(team: Team, scoring: _Scoring, seeds: tuple[int, ...]) -> None:
    name = f"P{scoring.record.number}"
    team.say(f"  Scoring {name}: {team.n_folds} folds, {len(seeds)} seed(s)")
    if isinstance(scoring.training, NeuralTraining):
        assert team.fine_tune is not None and scoring.candidate.package is not None
        retrieval_cv.score_folds(
            team.engine,
            team.executor,
            team.fine_tune.encoder,
            team.evaluation_dir,
            run=scoring.run,
            data=team.data,
            experiment_id=scoring.candidate.experiment_id,
            files=scoring.candidate.files,
            package=scoring.candidate.package,
            training=scoring.training,
            limits=team.fine_tune.limits,
            seeds=seeds,
            say=team.say,
        )
        return
    cross_validation.score_candidate(
        team.engine,
        team.executor,
        team.evaluator,
        team.evaluation_dir,
        run=scoring.run,
        data=team.data,
        experiment_id=scoring.candidate.experiment_id,
        files=scoring.candidate.files,
        training=scoring.training,
        limits=team.limits,
        seeds=seeds,
        say=team.say,
    )


def _score(team: Team, state: State) -> State:
    scoring = _begin_scoring(team, state["pick"])
    record, candidate = scoring.record, scoring.candidate
    for seeds in team.judge.stages(nominated=state.get("nominated", False)):
        try:
            _score_folds(team, scoring, seeds)
        except CapError as error:
            _end_untested(team, candidate.experiment_id, Outcome.STOPPED, str(error))
            raise
        except cross_validation.CutOff as error:
            # Its code is too slow. That counts as a round without progress, so that slow ideas
            # cannot go on for ever.
            outcome = Outcome.IMPLEMENTATION_FAILED
            _end_untested(team, candidate.experiment_id, outcome, str(error))
            team.say(f"  {state['pick']} is untested. {error}")
            return {"next": "begin", "reason": str(error)}
        except (FitError, EvaluationError) as error:
            return _scoring_failed(team, state["pick"], candidate.experiment_id, error)
        with Session(team.engine) as session:
            verdict = _judge(team, session, record, seeds)
        if verdict.decision != acceptance.Decision.MORE_SEEDS:
            break
        team.say(f"  {'; '.join(verdict.reasons)}: running the other seeds")
    return {"next": "decide"}


def _scoring_failed(team: Team, pick: str, experiment_id: UUID, error: MlteamError) -> State:
    """What a failed fold means for its experiment, by the cause recorded for the fold."""
    recorded = (Outcome.IMPLEMENTATION_FAILED, Outcome.INVALID_PACKAGE, Outcome.UNDETERMINED)
    with Session(team.engine) as session:
        failed = session.execute(
            select(LogicalJob.status, LogicalJob.status_reason).where(
                LogicalJob.experiment_id == experiment_id,
                LogicalJob.split == JobSplit.CV,
                LogicalJob.status.in_(recorded),
            )
        ).first()
    if failed is None:
        # The infrastructure, or another command: nothing is wrong with the candidate.
        raise MlteamError(
            f"scoring {pick} stopped: {error}\nFinished folds are kept. To go on from this one, "
            "repeat the mlteam improve command"
        ) from error
    status, why = failed
    if status == Outcome.UNDETERMINED:
        # The reason is the evaluator's, which agents never see.
        text = "Scoring a fold failed, and the cause is not known"
        _end_untested(team, experiment_id, status, text, private_note=why)
        return {"next": "hold", "reason": f"{pick}: {text.lower()}. {why}"}
    text = f"Its code worked on the sample, but training on a fold {why}"
    _end_untested(team, experiment_id, status, text)
    team.say(f"  {pick} is {notebook.MEANING[status]}. {text}")
    return {"next": "begin", "reason": text}


def _end_untested(
    team: Team, experiment_id: UUID, outcome: Outcome, reason: str, private_note: str | None = None
) -> None:
    with Session(team.engine) as session, session.begin():
        lock_run(session, team.run_id)
        experiment = session.get_one(Experiment, experiment_id)
        experiment.status, experiment.status_reason = outcome, private_note or reason
        notebook.record(
            session,
            experiment_id,
            notebook.EntryKind.RESULT,
            "score",
            reason,
            status=outcome,
            private_note=private_note,
        )
        if team.remembers:
            run = session.get_one(Run, team.run_id)
            reflection.record_untested(session, run, experiment_id, reason)


def _losses(team: Team, session: Session, experiment_id: UUID, seeds: tuple[int, ...]) -> Any:
    ruled = (team.judge.primary_metric, *team.judge.guard_metrics)
    tables = {
        metric: cross_validation.loss_table(session, experiment_id, metric, seeds)
        for metric in dict.fromkeys(ruled)
    }
    folds_hash = session.get_one(Experiment, experiment_id).folds_hash
    rows, _ = tables[team.judge.primary_metric]
    by_metric = {metric: losses for metric, (_, losses) in tables.items()}
    return acceptance.Losses(folds_hash or "", rows, seeds, by_metric)


def _judge(
    team: Team, session: Session, record: ProposalRecord, seeds: tuple[int, ...]
) -> acceptance.Verdict:
    """The ruling on the proposal with these seeds, against the champion that it changed."""
    assert record.experiment_id is not None
    champion = acceptance.Champion(
        record.parent_id,
        _champion_number(session, record.parent_id),
        _losses(team, session, record.parent_id, _champion_seeds(team, session, record.parent_id)),
    )
    candidate = acceptance.Candidate(
        record.experiment_id,
        proposals.as_proposal(session, record),
        _losses(team, session, record.experiment_id, seeds),
    )
    verdict, _ = team.judge.judge(champion, candidate)
    return verdict


def _champion_number(session: Session, experiment_id: UUID) -> int:
    return session.scalars(
        select(Champion.number).where(Champion.experiment_id == experiment_id)
    ).one()


def _seeds_run(team: Team, session: Session, experiment_id: UUID) -> tuple[int, ...]:
    """The first seeds, or all of them: whichever stage of scoring the experiment finished. All are
    the fresh ones, for a try that was nominated.
    """
    done = cross_validation.scored_seeds(session, experiment_id, team.n_folds)
    every = team.judge.stages(nominated=True)[-1]
    return every if done.issuperset(every) else team.judge.first_seeds()


def _champion_seeds(team: Team, session: Session, experiment_id: UUID) -> tuple[int, ...]:
    """The seeds that made it the champion: the fresh ones, if it was a try. Its first seed is left
    out then, as it helped to choose it.
    """
    every = team.judge.stages(nominated=True)[-1]
    done = cross_validation.scored_seeds(session, experiment_id, team.n_folds)
    return every if done.issuperset(every) else team.judge.seeds


def _decide(team: Team, state: State) -> State:
    """Record the ruling: the experiment's end, both notebook entries and any new champion, in one
    transaction. A step that is resumed after that changes nothing.
    """
    with Session(team.engine) as session, session.begin():
        run = lock_run(session, team.run_id)
        record = proposals.find(session, run.id, state["pick"])
        assert record.experiment_id is not None
        experiment = session.get_one(Experiment, record.experiment_id)
        ruled = (Outcome.ACCEPTED, Outcome.REJECTED, Outcome.EVALUATED)
        if experiment.status in ruled:
            return {"next": "critique"}
        if proposals.load_parent(session, run).experiment_id != record.parent_id:
            raise MlteamError(
                f"{state['pick']} changed an experiment that is no longer the champion"
            )
        verdict = _judge(team, session, record, _seeds_run(team, session, experiment.id))
        number = _champion_number(session, record.parent_id)
        reasons = "; ".join(verdict.reasons)
        gains = {metric: _gain(gain) for metric, gain in verdict.gains.items()}
        explored: dict[str, Any] = {}
        if (how := team.judge.exploration) is not None:
            # A try and its nomination are one experiment, so their entries name their rounds.
            explored = {"round": state["round"]}
            if verdict.flag is not None:
                explored |= {"flag": verdict.flag.value, "margin": how.margin}
        notebook.record(
            session,
            experiment.id,
            notebook.EntryKind.RESULT,
            "score",
            _key_result(team, session, experiment.id, verdict, number),
            status=Outcome.EVALUATED,
            details={"seeds": list(verdict.seeds), "gains": gains, **explored},
        )
        experiment.status, experiment.status_reason = verdict.outcome, reasons
        if verdict.outcome == Outcome.ACCEPTED:
            session.add(Champion(run_id=run.id, number=number + 1, experiment_id=experiment.id))
            text = f"Accepted as champion {number + 1}: {reasons}"
        elif verdict.decision == acceptance.Decision.KEEP:
            text = f"Stays alive as a try; champion {number} stands: {reasons}"
        elif verdict.decision == acceptance.Decision.DROP:
            text = f"Dropped after the first seeds; champion {number} stands: {reasons}"
        else:
            text = f"Rejected; champion {number} stands: {reasons}"
        notebook.record(
            session,
            experiment.id,
            notebook.EntryKind.DECISION,
            "decide",
            text,
            status=verdict.outcome,
            details={
                "policy": verdict.policy,
                "decision": verdict.decision.value,
                "champion": str(verdict.champion_id),
                "seeds": list(verdict.seeds),
                "gains": gains,
                **explored,
            },
        )
    if verdict.outcome == Outcome.ACCEPTED:
        # Keep source evidence even for the final champion. Spend only when proposing.
        team.implementation(summarize=False)
    team.say(f"  {state['pick']}: {text}")
    return {"next": "critique"}


def _gain(gain: acceptance.PairedGain) -> dict[str, float | None]:
    """All that another threshold needs to be tried on the same numbers."""
    return {
        "mean": gain.mean,
        "s_row": gain.s_row,
        "s_seed": gain.s_seed,
        "se": gain.se,
        "t": gain.t,
        **({} if gain.df is None else {"df": gain.df}),
    }


def _key_result(
    team: Team, session: Session, experiment_id: UUID, verdict: acceptance.Verdict, number: int
) -> str:
    gain = verdict.gains[verdict.primary_metric]
    t = "none" if gain.t is None else f"{gain.t:.2f}"
    # In this text, as the short notebook that agents get has no other word on a try.
    flagged = "" if verdict.flag is None else f". A try, flagged {verdict.flag}: "
    flagged += "" if verdict.flag is None else "; ".join(verdict.reasons)
    scores = []
    for metric in verdict.gains:
        _, losses = cross_validation.loss_table(session, experiment_id, metric, verdict.seeds)
        scores.append(f"{LABELS[metric]} {mean_score(metric, losses):.4f}")
    return (
        f"Cross-validated {', '.join(scores)}, over {team.n_folds} folds x {len(verdict.seeds)} "
        f"seeds. Gain over champion {number} in {LABELS[verdict.primary_metric]}: "
        f"{gain.mean:.4f} (t {t}){flagged}"
    )


def _critique(team: Team, state: State) -> State:
    with Session(team.engine) as session:
        record = proposals.find(session, team.run_id, state["pick"])
        assert record.experiment_id is not None
        experiment_id = record.experiment_id
        # A try that was nominated is reviewed again: what counts is what came after the ruling.
        steps = session.scalars(
            select(NotebookEntry.step)
            .where(
                NotebookEntry.experiment_id == experiment_id,
                NotebookEntry.step.in_(("decide", "critique")),
            )
            .order_by(NotebookEntry.id.desc())
            .limit(1)
        )
        reviewed = steps.first() == "critique"  # The command stopped right after the review.
        case = None if reviewed else _case(team, session, record, experiment_id)
    if case is None:
        _reflect(team, state["pick"])
        return {"next": "begin"}
    review = critic.run_node(
        team.engine, team.ask(), team.models.critique, experiment_id=experiment_id, case=case
    )
    team.say(f"  Critic: {review.summary}")
    for concern in review.concerns:
        team.say(f"    {concern.severity}, {concern.kind}: {concern.what}")
    _reflect(team, state["pick"])
    return {"next": "begin"}


def _reflection_limits(team: Team) -> reflection.Limits:
    return reflection.Limits(
        noise=team.settings.reflect_noise,
        diff_characters=team.settings.reflect_diff_characters,
        min_gain=team.resolved.min_gain or 0.0,
        primary_metric=team.judge.primary_metric,
    )


def _where_it_moved(
    session: Session,
    run: Run,
    experiment_id: UUID,
    queries: slices.Queries,
    limits: slices.Limits,
) -> list[str]:
    said = slices.moved(session, run, experiment_id, queries, limits)
    return [f"The change on each slice of the queries: {said}"] if said else []


_LOOKED_BACK = "look_back"


def _look_back(team: Team) -> None:
    """Before the campaign's first proposals: find out why earlier tries on the data lost, for those
    that no one looked at. Once for each campaign, so a try whose call failed is not asked about
    again.
    """
    if not team.remembers:
        return
    with Session(team.engine, expire_on_commit=False) as session:
        run = session.get_one(Run, team.run_id)
        done = session.scalar(
            select(NotebookEntry.id)
            .join(Experiment, Experiment.id == NotebookEntry.experiment_id)
            .where(Experiment.run_id == run.id, NotebookEntry.step == _LOOKED_BACK)
            .limit(1)
        )
        if done is not None or not campaigns.unexplained(session, run):
            return
    queries, limits = team.queries(run), slices.Limits.of(team.settings)

    def where(past: campaigns.PastTry) -> list[str]:
        if queries is None:
            return []
        with Session(team.engine) as session:
            return _where_it_moved(session, past.run, past.experiment.id, queries, limits)

    looked = reflection.look_back(
        team.engine,
        team.ask(),
        team.models.diagnose,
        run_id=team.run_id,
        limits=_reflection_limits(team),
        where=where,
    )
    lines = [
        f"{past.name}: still unknown, as the diagnostician gave no usable answer"
        if judged is None
        else f"{past.name}: {judged.status}, cause {judged.cause}"
        for past, judged in looked
    ]
    told = "\n".join(["Why earlier tries on this dataset lost", *lines])
    _note(team, notebook.EntryKind.RESULT, _LOOKED_BACK, told)
    for line in lines:
        team.say(f"  Looked back at {line}")


def _reflect(team: Team, pick: str) -> None:
    """Record what became of the try's prediction and, if it has ended, of its idea. That comes
    after the review, as a concern of the critic can be evidence. The critic does not get any of it.
    """
    if not team.remembers:
        return
    with Session(team.engine, expire_on_commit=False) as session:
        run = session.get_one(Run, team.run_id)
        record = proposals.find(session, run.id, pick)
        experiment = session.get_one(Experiment, record.experiment_id)
    where: list[str] = []
    limits = slices.Limits.of(team.settings)
    if (queries := team.queries(run)) is not None:
        with Session(team.engine) as session, session.begin():
            slices.record_outcome(session, run, record, queries, limits)
            if experiment.status == Outcome.REJECTED:
                where = _where_it_moved(session, run, experiment.id, queries, limits)
    judged = reflection.run_node(
        team.engine,
        team.ask(),
        team.models.diagnose,
        run_id=team.run_id,
        record=record,
        limits=_reflection_limits(team),
        where=where,
    )
    if judged is not None:
        cause = "" if judged.cause is None else f", cause {judged.cause}"
        team.say(f"  The idea is {judged.status}{cause}: {judged.why}")


def _case(team: Team, session: Session, record: ProposalRecord, experiment_id: UUID) -> critic.Case:
    """The evidence and nothing else: no ruling, no lead, no notebook."""
    rule = team.judge.policy
    if not isinstance(rule, acceptance.StatisticalRule):
        rule = acceptance.StatisticalRule.from_settings(team.resolved)
    seeds = _seeds_run(team, session, experiment_id)
    theirs = _champion_seeds(team, session, record.parent_id)
    champion = team.judge.facing(_losses(team, session, record.parent_id, theirs), seeds)
    champion_seeds: Literal["same", "mean", "others"] = "same"
    if team.explores and seeds == team.judge.first_seeds():
        champion_seeds = "mean"
    elif team.explores and seeds != theirs:
        champion_seeds = "others"
    run = session.get_one(Run, team.run_id)
    config = proposals.read_config(record.config)
    base = None
    if record.base_id is not None:
        made = session.scalars(
            select(ProposalRecord).where(ProposalRecord.experiment_id == record.base_id)
        ).one()
        base = proposals.read_draft(made.draft, proposals.read_config(made.config))
    return critic.build_case(
        proposal=critic.Change.of(proposals.read_draft(record.draft, config), base),
        code_diff=engineer.built(session, experiment_id).diff,
        method=critic.Method(
            brief=run.brief,
            target=team.spec.problem.target,
            columns=team.spec.data.columns,
            dropped_columns=[] if isinstance(config, NeuralConfig) else config.drop_columns,
            primary_metric=team.judge.primary_metric,
            rows=len(champion.row_ids),
            n_folds=team.n_folds,
            seeds_run=list(seeds),
            seeds_planned=len(team.judge.seeds),
            group_column=require_rules(session, run.data_hash).group_column,
            champion_seeds=champion_seeds,
        ),
        rule=rule,
        champion=champion,
        candidate=_losses(team, session, experiment_id, seeds),
    )


# Pausing and ending.


def _wait(team: Team, state: State) -> State:
    """Until an answer lets something run, or nothing is left to answer."""
    with Session(team.engine) as session, session.begin():
        approvals.apply_top_up(session, team.run_id)
        campaign = team.campaign(session, state["round"])
        offered = _offered(session, team.run_id, state["round"], state["turn"])
        allowed = policy.review(offered, campaign, team.policy_limits).allowed
    if campaign.request_waiting and not allowed:
        raise approvals.Paused(f"{state['reason']}. After your answer, repeat the command")
    return {}


def _hold(team: Team, state: State) -> State:
    """After a failure that is not the idea's nor the agents': until the user looks."""
    with Session(team.engine) as session:
        record = proposals.find(session, team.run_id, state["pick"])
        assert record.experiment_id is not None
        experiment = session.get_one(Experiment, record.experiment_id)
        unknown = experiment.status == Outcome.UNDETERMINED
    if unknown and not team.reviewed:
        raise approvals.Paused(
            f"{state['reason']}\nIt is recorded as undetermined, which counts against no one. Look "
            "at it (mlteam ui has the logs), then repeat the command with --reviewed. The idea "
            "stays untested"
        )
    if not unknown and not team.repeated:
        raise approvals.Paused(
            f"{state['reason']}\nThat is a fault of the infrastructure, not of the idea. Once it "
            "is fixed, repeat the command"
        )
    if unknown:
        text = "The user looked at the failure and let the campaign go on"
        with Session(team.engine) as session, session.begin():
            kind = notebook.EntryKind.DECISION
            notebook.record(session, record.experiment_id, kind, "review", text)
    # Each covers one failure only.
    team.reviewed = team.repeated = False
    return {}


def _end(team: Team, state: State) -> State:
    reason = state["reason"]
    approvals.withdraw_waiting(
        team.engine, team.run_id, "the campaign has ended", keep_test_set=True
    )
    _note(team, notebook.EntryKind.DECISION, "end", f"The campaign ended: {reason}")
    return {}


def _note(team: Team, kind: notebook.EntryKind, step: str, summary: str) -> None:
    """An entry about the campaign goes on its current champion, and has no status: it judges no
    idea.
    """
    with Session(team.engine) as session, session.begin():
        run = lock_run(session, team.run_id)
        champion = proposals.load_parent(session, run).experiment_id
        notebook.record(session, champion, kind, step, summary)
