import { Link, useParams } from "react-router";
import { useApi } from "../api";
import { StartRun } from "../components/Actions";
import { Head } from "../components/Head";
import {
  Badge, Card, type Column, Facts, Loading, NotRecorded, Stat, Stats, Table, paths,
} from "../components/ui";
import { gpu, count, day, number, usd } from "../format";
import type { Version } from "../types";

type Row = Version["runs"][number];

export function VersionPage() {
  const { name = "", version = "" } = useParams();
  const found = useApi<Version>(
    `/datasets/${encodeURIComponent(name)}/versions/${encodeURIComponent(version)}`,
    (data) => (data?.runs.some((run) => run.driven) ? "soon" : "later"),
  );
  return (
    <>
      <Head
        trail={[
          { name: "Datasets", to: "/" },
          { name, to: paths.dataset(name) },
        ]}
        name={version}
        title={
          <>
            {name} <span className="mono quiet">{version}</span>
          </>
        }
        side={<StartRun />}
      >
        {found.data && (
          <Stats>
            <Stat name="Runs" value={found.data.runs.length} />
            <Stat name="Tries" value={found.data.runs.reduce((sum, run) => sum + run.tries, 0)} />
            <Stat name="Spent" value={usd(found.data.runs.reduce((sum, run) => sum + run.cost_usd, 0))} />
            <Stat
              name="Test set"
              value={found.data.test_set.opened ? "Opened" : "Sealed"}
              note={found.data.test_set.opened ? day(found.data.test_set.opened) : "no one has seen it"}
            />
          </Stats>
        )}
      </Head>
      <Loading of={found}>
        {(data) => (
          <>
            <Card title="Runs" flush>
              <Table caption="Runs on this data" columns={COLUMNS} rows={data.runs} id={(run) => run.id} />
            </Card>
            <div className="halves">
              <Card title="How it is scored">
                {data.rules ? (
                  <Facts
                    facts={[
                      ["Target", data.rules.target],
                      ["Metric", data.rules.label],
                      ["Folds and seeds", `${data.rules.n_folds} folds, ${count(data.rules.n_seeds, "seed")}`],
                      ["Groups kept together", data.rules.group_column ?? "None"],
                      ["Frozen", day(data.rules.frozen)],
                    ]}
                  />
                ) : (
                  <p>
                    <NotRecorded what="Rules" />. They are fixed by mlteam freeze, or at a run's first score.
                  </p>
                )}
                {data.thresholds.map((one) => (
                  <p key={one.metric} className="quiet small">
                    Smallest gain that counts in {one.label}: {one.value}, measured over{" "}
                    {count(one.seeds ?? 0, "seed")}.
                  </p>
                ))}
              </Card>
              <Card title="Sealed test set">
                {data.test_set.opened === null ? (
                  <p>It is still sealed. It opens once, for the final test of the runs that you name.</p>
                ) : data.test_set.scores.length ? (
                  <Table
                    caption="Scores on the test set"
                    columns={[
                      { name: "Run", cell: (one) => <Link to={paths.run(one.run_id)}>{one.run_id.slice(0, 8)}</Link> },
                      { name: "Model", cell: (one) => (one.of_baseline ? "Baseline" : "Champion") },
                      { name: "Metric", cell: (one) => one.label },
                      { name: "Score", cell: (one) => number(one.value), right: true },
                    ]}
                    rows={data.test_set.scores}
                    id={(one) => `${one.run_id}${one.label}${one.of_baseline}`}
                  />
                ) : (
                  <p>It was opened {day(data.test_set.opened)}, and no score is recorded yet.</p>
                )}
              </Card>
            </div>
          </>
        )}
      </Loading>
    </>
  );
}

const COLUMNS: Column<Row>[] = [
  {
    name: "Run",
    cell: (run) => (
      <Link className="strong" to={paths.run(run.id)}>
        <span className="mono">{run.id.slice(0, 8)}</span>
      </Link>
    ),
  },
  { name: "Started", cell: (run) => day(run.started) },
  { name: "State", cell: (run) => <Badge state={run.state} text={run.status} /> },
  {
    name: "Baseline scored",
    cell: (run) =>
      run.score ? (
        <span className="nowrap">
          {number(run.score.value)} <span className="quiet">{run.score.label}</span>
        </span>
      ) : (
        <span className="quiet">Not scored</span>
      ),
  },
  { name: "Rounds", cell: (run) => run.rounds, right: true },
  { name: "Ideas", cell: (run) => run.ideas, right: true },
  { name: "Tried", cell: (run) => run.tries, right: true },
  {
    name: "Best model",
    cell: (run) => (run.champion === null ? "–" : run.champion === 1 ? "The baseline" : `Champion ${run.champion}`),
  },
  { name: "Trains on", cell: (run) => (run.trains_on ? gpu(run.trains_on) : <NotRecorded />) },
  { name: "Spent", cell: (run) => `${usd(run.cost_usd)} of ${usd(run.budget_usd)}`, right: true },
];
