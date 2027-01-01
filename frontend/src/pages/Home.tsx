import { Link } from "react-router";
import { useApi } from "../api";
import { StartRun } from "../components/Actions";
import { countWaiting } from "../components/Commands";
import { Head } from "../components/Head";
import { Waiting } from "../components/Requests";
import { Badge, Card, type Column, Empty, Loading, Table, paths } from "../components/ui";
import { count, day, number, time, usd } from "../format";
import type { Dataset, DatasetVersion, Home } from "../types";

export function HomePage() {
  const home = useApi<Home>("/home", (data) => (data?.running.length ? "soon" : "later"));
  return (
    <>
      <Head trail={[]} name="Datasets" title="Datasets" side={<StartRun />}>
        <p className="lead">
          {home.data
            ? `${countWaiting(home.data.waiting.length)}, and ${home.data.running.length ? count(home.data.running.length, "run is going", "runs are going") : "nothing is running"}.`
            : "What the agents did on each dataset, down to every line that they changed."}
        </p>
      </Head>
      <Loading of={home}>
        {(data) => (
          <>
            {data.waiting.length > 0 && (
              <Card title="Waiting for you" className="attention">
                {data.waiting.map((one) => (
                  <Waiting key={one.id} request={one} named />
                ))}
              </Card>
            )}
            {data.running.map(({ run, headline, now }) => (
              <Card
                key={run.id}
                className="running"
                title={<Link to={paths.run(run.id)}>{run.run_key}</Link>}
                side={<Badge state="running" />}
              >
                <p className="lead">
                  {now ? `${now.title}${now.round ? `, round ${now.round}` : ""}` : run.status}
                  {now?.seconds != null && <span className="quiet"> for {time(now.seconds)}</span>}
                </p>
                <p>{now?.doing}</p>
                {headline && <p className="quiet">{headline}</p>}
              </Card>
            ))}
            {data.datasets.length ? (
              <div className="datasets">
                {data.datasets.map((one) => (
                  <DatasetCard key={one.name} dataset={one} />
                ))}
              </div>
            ) : (
              <Empty>No run yet. Start one with the button above, or with mlteam run.</Empty>
            )}
          </>
        )}
      </Loading>
    </>
  );
}

function DatasetCard({ dataset }: { dataset: Dataset }) {
  return (
    <Card
      flush
      title={<Link to={paths.dataset(dataset.name)}>{dataset.name}</Link>}
      side={<span className="quiet">{count(dataset.versions.length, "version")}</span>}
    >
      <Versions name={dataset.name} versions={dataset.versions} />
    </Card>
  );
}

export function Versions({ name, versions }: { name: string; versions: DatasetVersion[] }) {
  const columns: Column<DatasetVersion>[] = [
    {
      name: "Version",
      cell: (one) => (
        <Link className="strong mono" to={paths.version(name, one.version)}>
          {one.version}
        </Link>
      ),
    },
    { name: "Scored by", cell: (one) => one.rules?.label ?? "Not frozen yet" },
    { name: "Runs", cell: (one) => number(one.runs, 0), right: true },
    { name: "Tries", cell: (one) => number(one.tries, 0), right: true },
    { name: "Spent", cell: (one) => usd(one.cost_usd), right: true },
    { name: "Test set", cell: (one) => (one.opened ? `Opened ${day(one.opened)}` : "Sealed") },
    { name: "Latest run", cell: (one) => day(one.latest), right: true },
    {
      name: "Now",
      cell: (one) => (one.running ? <Badge state="running" /> : <span className="quiet">Idle</span>),
    },
  ];
  return <Table caption={`Versions of ${name}`} columns={columns} rows={versions} id={(one) => one.version} />;
}
