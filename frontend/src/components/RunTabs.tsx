import { type ReactNode, useState } from "react";
import { useApi } from "../api";
import { capital, count, day, gain, number, time, usd } from "../format";
import type {
  AgentsTab, ChampionsTab, FoldsTab, GroupsTab, JobLog, NotebookTab, ProblemsTab, ScoresTab, Spread,
  StepRow, StepsTab,
} from "../types";
import { Chart } from "./Chart";
import { Calls, Entries, Jobs } from "./Details";
import {
  Badge, Card, Empty, Facts, Loading, Log, More, Notice, NotRecorded, Said, Table, Tabs, TryLink,
} from "./ui";

/** Everything else of a run, each asked for when it is opened. */
export function RunTabs(props: {
  run: string;
  live: boolean;
  problems: number;
  activity: Happened[];
  chosen: string;
  choose: (id: string) => void;
}) {
  const { run, live, chosen } = props;
  const views: Record<string, [ReactNode, () => ReactNode]> = {
    scores: ["Scores and noise", () => <Scores {...{ run, live }} />],
    groups: ["Error groups", () => <Groups {...{ run, live }} />],
    champions: ["Champions", () => <Champions {...{ run, live }} />],
    folds: ["Folds", () => <Folds {...{ run, live }} />],
    agents: ["Agent calls", () => <Agents {...{ run, live }} />],
    notebook: ["Notebook", () => <Notebook {...{ run, live }} />],
    steps: ["Steps", () => <Steps {...{ run, live }} />],
    log: [
      "Log",
      () => (
        <div className="halves">
          <Card title="Latest events">
            <Activity of={props.activity} />
          </Card>
          <Card title="Log of the job">
            <LiveLog {...{ run, live }} />
          </Card>
        </div>
      ),
    ],
    problems: [
      <>
        Problems {props.problems > 0 && <span className="count tone-bad">{props.problems}</span>}
      </>,
      () => <Problems {...{ run, live }} />,
    ],
  };
  const shown = views[chosen] ? chosen : "scores";
  return (
    <Tabs
      label="Everything about this run"
      tabs={Object.entries(views).map(([id, [name]]) => ({ id, name }))}
      chosen={shown}
      choose={props.choose}
    >
      {views[shown]?.[1]()}
    </Tabs>
  );
}

type Of = { run: string; live: boolean };

function useTab<T>({ run, live }: Of, name: string) {
  return useApi<T>(`/runs/${run}/tabs/${name}`, live ? "soon" : "later");
}

type Happened = { at: string; text: string };

export function Activity({ of }: { of: Happened[] }) {
  if (!of.length) return <Empty>Nothing has happened yet.</Empty>;
  return (
    <ol className="activity">
      {of.map((event, at) => (
        <li key={at}>
          <time className="quiet">{day(event.at)}</time> {event.text}
        </li>
      ))}
    </ol>
  );
}

export function LiveLog({ run, live }: Of) {
  const found = useApi<JobLog>(`/runs/${run}/log`, live ? "soon" : "later");
  return (
    <Loading of={found}>
      {(log) => (
        <>
          {log.job && <h3>{capital(log.job)}</h3>}
          {log.job ? <Log {...log} /> : <Empty>{log.text}</Empty>}
        </>
      )}
    </Loading>
  );
}

function Scores(of: Of) {
  const found = useTab<ScoresTab>(of, "scores");
  return (
    <Loading of={found}>
      {(data) =>
        data.candidates.length ? (
          <div className="stack">
            {data.candidates.map((one) => (
              <section key={one.experiment} className="block">
                <h3>
                  <TryLink run={of.run} name={one.name} /> <Badge state={one.status} />
                  <span className="quiet"> against champion {one.champion}</span>
                </h3>
                <Said>{one.hypothesis}</Said>
                <SpreadOf of={one} />
              </section>
            ))}
          </div>
        ) : (
          <Empty>{data.nothing}</Empty>
        )
      }
    </Loading>
  );
}

/** A candidate beside the champion on each fold and seed. */
export function SpreadOf({ of }: { of: Spread }) {
  return (
    <>
      <p>{of.ruling}</p>
      {of.cut_off && <Notice tone="warn">The time limit cut off some of its fits, so they may score worse.</Notice>}
      <div className="halves">
        <Chart data={of.gains} />
        <Chart data={of.spread} />
      </div>
      <p className="quiet small">{of.note}</p>
      <More title="The same in a table">
        <Table
          caption="Loss on each fold and seed"
          columns={[
            { name: "Seed", cell: (pair) => pair.seed, right: true },
            { name: "Fold", cell: (pair) => pair.fold, right: true },
            { name: "Champion's loss", cell: (pair) => number(pair.champion, 5), right: true },
            { name: "Candidate's loss", cell: (pair) => number(pair.candidate, 5), right: true },
            { name: "Gain", cell: (pair) => gain(pair.gain, 5), right: true },
          ]}
          rows={of.pairs}
          id={(pair) => `${pair.seed}-${pair.fold}`}
        />
      </More>
    </>
  );
}

function Groups(of: Of) {
  const found = useTab<GroupsTab>(of, "groups");
  return (
    <Loading of={found}>
      {(data) =>
        data.diagnoses.length ? (
          <div className="stack">
            {data.diagnoses.map((one) => (
              <section key={one.champion} className="block">
                <h3>Where champion {one.champion} fails</h3>
                <Said>{one.summary}</Said>
                <p className="quiet small">{one.note}</p>
                {one.chart && <Chart data={one.chart} />}
                {one.findings.length ? (
                  <Table
                    caption={`Groups where champion ${one.champion} fails`}
                    columns={[
                      { name: "Group", cell: (row) => <strong>{row.id}</strong> },
                      { name: "Where", cell: (row) => row.where, wide: true },
                      { name: "Kind", cell: (row) => row.kind },
                      { name: one.of_queries ? "Queries" : "Rows", cell: (row) => row.size.toLocaleString("en"), right: true },
                      ...(one.findings[0]?.scores ?? []).map((score, at) => ({
                        name: capital(score.label),
                        right: true,
                        cell: (row: (typeof one.findings)[number]) => (
                          <span className="nowrap">
                            {number(row.scores[at]?.value, 3)}
                            {row.scores[at]?.elsewhere != null && (
                              <span className="quiet"> vs {number(row.scores[at]?.elsewhere, 3)}</span>
                            )}
                          </span>
                        ),
                      })),
                      { name: "z", cell: (row) => number(row.z, 1), right: true },
                      { name: "Likely cause, a guess", cell: (row) => row.cause ?? <NotRecorded />, wide: true },
                    ]}
                    rows={one.findings}
                    id={(row) => row.id}
                  />
                ) : (
                  <Empty>No group stands out.</Empty>
                )}
              </section>
            ))}
          </div>
        ) : (
          <Empty>No champion was diagnosed yet.</Empty>
        )
      }
    </Loading>
  );
}

function Champions(of: Of) {
  const found = useTab<ChampionsTab>(of, "champions");
  return (
    <Loading of={found}>
      {(data) =>
        data.champions.length ? (
          <>
            {data.chart && <Chart data={data.chart} />}
            <Table
              caption="Champions"
              columns={[
                { name: "Champion", cell: (one) => <strong>{one.champion}</strong> },
                { name: "From", cell: (one) => <TryLink run={of.run} name={one.proposal} /> },
                { name: "Since", cell: (one) => day(one.since) },
                { name: "Idea", cell: (one) => one.hypothesis, wide: true },
                {
                  name: "Scores",
                  cell: (one) =>
                    one.scores.map((score) => (
                      <span key={score.label} className="nowrap block-line">
                        {score.label} {number(score.value)} <span className="quiet">± {number(score.se)}</span>
                      </span>
                    )),
                },
              ]}
              rows={data.champions}
              id={(one) => one.champion}
            />
          </>
        ) : (
          <Empty>There is no champion yet.</Empty>
        )
      }
    </Loading>
  );
}

function Folds(of: Of) {
  const found = useTab<FoldsTab>(of, "folds");
  return (
    <Loading of={found}>
      {({ summary, fits, metrics }) => (
        <>
          {summary === null ? (
            <Empty>This run was not cross-validated.</Empty>
          ) : (
            <>
              <p>
                {summary.done} of {summary.total} fits of the baseline are scored
                {summary.failed > 0 && `, and ${summary.failed} failed`}. It uses {count(summary.n_seeds, "seed")}, and{" "}
                {summary.frozen_seeds} are frozen.
              </p>
              {summary.cut_off && <Notice tone="warn">{summary.cut_off}</Notice>}
              {summary.noise.length > 0 && (
                <Table
                  caption="Scores and their noise"
                  columns={[
                    { name: "Metric", cell: (one) => one.label },
                    { name: "Mean", cell: (one) => number(one.mean), right: true },
                    { name: "Noise of rows", cell: (one) => number(one.row_noise, 5), right: true },
                    { name: "Noise of seeds", cell: (one) => number(one.seed_noise, 5), right: true },
                    { name: "Standard error", cell: (one) => number(one.se, 5), right: true },
                    { name: "Gain from luck alone", cell: (one) => number(one.reseed_gain, 5), right: true },
                  ]}
                  rows={summary.noise}
                  id={(one) => one.metric}
                />
              )}
            </>
          )}
          <h3>Every fit</h3>
          <Jobs run={of.run} jobs={fits} metrics={metrics} />
        </>
      )}
    </Loading>
  );
}

function Agents(of: Of) {
  const found = useTab<AgentsTab>(of, "agents");
  return (
    <Loading of={found}>
      {(data) => (
        <div className="stack">
          {data.attempts.map((one) => (
            <section key={one.number} className="block">
              <h3>
                Attempt {one.number}{" "}
                <span className="quiet">
                  {count(one.calls.length, "call")}, {usd(one.cost_usd)}
                </span>
              </h3>
              <Calls run={of.run} calls={one.calls} />
            </section>
          ))}
        </div>
      )}
    </Loading>
  );
}

function Notebook(of: Of) {
  const found = useTab<NotebookTab>(of, "notebook");
  return <Loading of={found}>{(data) => <Entries entries={data.entries} />}</Loading>;
}

function Steps(of: Of) {
  const found = useTab<StepsTab>(of, "steps");
  const [logs, setLogs] = useState<number | null>(null);
  return (
    <Loading of={found}>
      {(data) => (
        <div className="stack">
          {data.attempts.map((one) => (
            <section key={one.number} className="block">
              <h3>Attempt {one.number}</h3>
              {one.recorded ? <StepTable name="Before the rounds" steps={one.steps} /> : <Empty>Its steps were not recorded.</Empty>}
              {one.loop.length > 0 && <StepTable name="Of the rounds, added up" steps={one.loop} />}
              {one.training && (
                <Facts
                  facts={[
                    ["Preset", one.training.preset],
                    ["Time limit", time(one.training.time_limit_s)],
                    ["Training took", time(one.training.train_s)],
                    ["Why", one.training.reason ?? <NotRecorded />],
                    ["Dropped columns", one.training.dropped_columns.join(", ") || "None"],
                  ]}
                />
              )}
              <button type="button" onClick={() => setLogs(logs === one.number ? null : one.number)}>
                {logs === one.number ? "Hide its log" : "Show its log"}
              </button>
              {logs === one.number && <AttemptLog run={of.run} number={one.number} />}
            </section>
          ))}
        </div>
      )}
    </Loading>
  );
}

function AttemptLog({ run, number: attempt }: { run: string; number: number }) {
  const found = useApi<{ text: string; cut: boolean }>(`/runs/${run}/attempts/${attempt}/log`);
  return <Loading of={found}>{(log) => <Log {...log} />}</Loading>;
}

function StepTable({ name, steps }: { name: string; steps: StepRow[] }) {
  return (
    <>
      <h4>{name}</h4>
      <Table
        caption={name}
        columns={[
          { name: "Step", cell: (step) => capital(step.name.replaceAll("_", " ")) },
          { name: "State", cell: (step) => <Badge state={step.status} /> },
          { name: "Started", cell: (step) => day(step.started) },
          { name: "Took", cell: (step) => time(step.seconds), right: true },
          { name: "Times", cell: (step) => step.times, right: true },
        ]}
        rows={steps}
        id={(step) => step.name}
      />
    </>
  );
}

function Problems(of: Of) {
  const found = useTab<ProblemsTab>(of, "problems");
  return (
    <Loading of={found}>
      {(data) => (
        <>
          {data.problems.length ? (
            <ul className="stack">
              {data.problems.map((one, at) => (
                <li key={at} className="block">
                  <p>
                    <strong>{one.what}</strong>{" "}
                    <span className="quiet">
                      {day(one.at)}
                      {one.attempt !== null && `, attempt ${one.attempt}`}
                    </span>
                  </p>
                  <Said mono>{one.detail}</Said>
                </li>
              ))}
            </ul>
          ) : (
            <Empty>Nothing went wrong.</Empty>
          )}
          <h3>Attempts</h3>
          <Table
            caption="Attempts of the run"
            columns={[
              { name: "Attempt", cell: (one) => one.number },
              { name: "State", cell: (one) => <Badge state={one.state} /> },
              { name: "Why", cell: (one) => one.reason ?? "–", wide: true },
              { name: "Retry", cell: (one) => (one.retry ? "Yes" : "No") },
            ]}
            rows={data.attempts}
            id={(one) => one.number}
          />
        </>
      )}
    </Loading>
  );
}
