import { useDeferredValue, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { useApi } from "../api";
import { Entries } from "../components/Details";
import { Head } from "../components/Head";
import { StatusBadge, cause, heldState } from "../components/Judged";
import {
  Badge, Card, type Column, Empty, Loading, More, NotRecorded, Stat, Stats, StateIcon, Table, Tabs, TryLink,
  paths,
} from "../components/ui";
import { capital, count, day, gain, usd } from "../format";
import type { Dataset, DatasetNotebook, History, HistoryTry } from "../types";
import { Versions } from "./Home";

export function DatasetPage() {
  const { name = "" } = useParams();
  const [search, setSearch] = useSearchParams();
  const base = `/datasets/${encodeURIComponent(name)}`;
  const dataset = useApi<Dataset>(base);
  const history = useApi<History>(`${base}/history`);
  const tab = search.get("view") ?? "ideas";
  const tries = history.data?.tries;
  const all = dataset.data?.versions ?? [];
  const sum = (of: "runs" | "tries" | "cost_usd") => all.reduce((total, one) => total + one[of], 0);
  return (
    <>
      <Head trail={[{ name: "Datasets", to: "/" }]} name={name} title={name}>
        {dataset.data && (
          <Stats>
            <Stat name="Runs" value={sum("runs")} />
            <Stat name="Ideas" value={tries?.length ?? "–"} note={tries && `${sum("tries")} tried`} />
            <Stat name="Accepted" value={tries?.filter((one) => one.state === "accepted").length ?? "–"} />
            <Stat name="Spent" value={usd(sum("cost_usd"))} />
          </Stats>
        )}
      </Head>
      {dataset.data && dataset.data.also.length > 0 && (
        <p className="quiet small">The same data was also recorded as {dataset.data.also.join(", ")}.</p>
      )}
      <Loading of={dataset}>
        {(data) => (
          <Card title="Versions" flush>
            <Versions name={data.name} versions={data.versions} />
          </Card>
        )}
      </Loading>
      <Tabs
        label="The project's notebook"
        tabs={[
          { id: "ideas", name: "Ideas by status" },
          { id: "history", name: "Every idea" },
          { id: "notebook", name: "Notebook" },
        ]}
        chosen={tab}
        choose={(id) => setSearch({ view: id }, { replace: true })}
      >
        {tab === "notebook" ? (
          <Notebook base={base} />
        ) : (
          <Loading of={history}>
            {(data) =>
              data.tries.length === 0 ? (
                <Empty>No idea yet. A campaign of a run on this data makes them.</Empty>
              ) : tab === "ideas" ? (
                <ByStatus tries={data.tries} />
              ) : (
                <Every tries={data.tries} />
              )
            }
          </Loading>
        )}
      </Tabs>
    </>
  );
}

// In the order of what to do with them. "Confounded" is never shown as a failure.
const GROUPS: { status: string | null; title: string; says: string }[] = [
  { status: "supported", title: "Supported", says: "The result speaks for the idea." },
  {
    status: "confounded",
    title: "Lost for another reason, open to retest",
    says: "Nothing shows that the idea itself failed. It can be tried again.",
  },
  { status: "untested", title: "Untested", says: "No rule has judged it yet, or it never had a fair test." },
  { status: "refuted", title: "Refuted", says: "It was tested, and it did not help." },
  { status: null, title: "No status recorded", says: "Most were refused as repeats or never picked, so there is nothing to judge." },
];

function ByStatus({ tries }: { tries: HistoryTry[] }) {
  const known = GROUPS.map((group) => group.status);
  const of = (one: HistoryTry) => {
    const status = one.assessment?.status ?? null;
    return known.includes(status) ? status : null;
  };
  const groups = GROUPS.map((group) => ({
    ...group,
    mine: tries.filter((one) => of(one) === group.status),
  }));
  return (
    <div className="ideas">
      <dl className="tally">
        {groups.map(({ status, title, mine }) => (
          <div key={title} className={mine.length ? undefined : "quiet"}>
            <dt>
              <StateIcon state={status ?? "untested"} /> {title}
            </dt>
            <dd>{mine.length}</dd>
          </div>
        ))}
      </dl>
      {groups.map((group) => {
        if (!group.mine.length) return null;
        // What was never run is out of the way, unless that is what the group is about.
        const aside = group.status === null ? group.mine.filter((one) => one.state === "not tested") : [];
        const mine = group.mine.filter((one) => !aside.includes(one));
        return (
          <section key={group.title} className="idea-group">
            <header>
              <h3>
                <StateIcon state={group.status ?? "untested"} /> {group.title}
                <span className="count">{group.mine.length}</span>
              </h3>
              <p className="quiet small">{group.says}</p>
            </header>
            <div>
              <Lines of={mine} />
              {aside.length > 0 && (
                <More title={`${count(aside.length, "idea")} that ${aside.length === 1 ? "was" : "were"} never tried`}>
                  <Lines of={aside} />
                </More>
              )}
            </div>
          </section>
        );
      })}
    </div>
  );
}

function Lines({ of }: { of: HistoryTry[] }) {
  return (
    <ul>
      {of.map((one) => (
        <IdeaLine key={`${one.run_id}${one.name}`} one={one} />
      ))}
    </ul>
  );
}

function IdeaLine({ one }: { one: HistoryTry }) {
  return (
    <li className="idea">
      <p className="idea-head">
        <TryLink run={one.run_id} name={one.name} />
        <Badge state={one.state} />
        {one.gain !== null && (
          <span className="mono">
            {gain(one.gain)} <span className="quiet">{one.metric}</span>
          </span>
        )}
        <span className="quiet small">
          <Link to={paths.run(one.run_id)}>run {one.run_id.slice(0, 8)}</Link>, {day(one.at)}
        </span>
      </p>
      <p className="idea-text">{one.hypothesis}</p>
      {one.assessment && (
        <p className="small quiet">
          {one.assessment.guess ? "Likely cause, a guess" : "Cause"}: {cause(one.assessment)}
          {!one.assessment.recorded && " (worked out now, not recorded)"}
        </p>
      )}
    </li>
  );
}

function Every({ tries }: { tries: HistoryTry[] }) {
  const [only, setOnly] = useState(true);
  const shown = only ? tries.filter((one) => one.tested || one.state.startsWith("refused")) : tries;
  const columns: Column<HistoryTry>[] = [
    { name: "Try", cell: (one) => <TryLink run={one.run_id} name={one.name} /> },
    { name: "Run", cell: (one) => <Link to={paths.run(one.run_id)}>{one.run_id.slice(0, 8)}</Link> },
    { name: "Idea", wide: true, cell: (one) => <span className="clamp">{one.hypothesis}</span> },
    { name: "Result", cell: (one) => <Badge state={one.state} /> },
    {
      name: "Better by",
      right: true,
      cell: (one) => (
        <span title={one.se === null ? undefined : `Standard error ${one.se.toFixed(5)}`}>{gain(one.gain)}</span>
      ),
    },
    {
      name: "Other scores",
      cell: (one) =>
        one.others.length ? (
          one.others.map((other) => (
            <span key={other.label} className="nowrap small">
              {other.label} {gain(other.gain)}{" "}
            </span>
          ))
        ) : (
          <span className="quiet">–</span>
        ),
    },
    { name: "Idea's status", cell: (one) => <StatusBadge of={one.assessment} /> },
    {
      name: "Prediction",
      cell: (one) => (one.prediction ? <Badge state={heldState(one.prediction)} /> : <NotRecorded />),
    },
    {
      name: "Flags",
      cell: (one) => {
        const said = [
          ...(one.flagged ? [count(one.flagged, "change")] : []),
          ...(one.duplicates?.flagged ? ["duplicate"] : []),
        ];
        if (said.length) return <Badge state="concern" text={said.join(", ")} />;
        return one.flagged === null && !one.duplicates ? <NotRecorded /> : <span className="quiet">None</span>;
      },
    },
    { name: "Compute", right: true, cell: (one) => usd(one.cost_usd) },
  ];
  return (
    <Card
      flush
      title={count(shown.length, "idea")}
      side={
        <label className="check">
          <input type="checkbox" checked={only} onChange={(event) => setOnly(event.target.checked)} />
          Only what was tried or refused
        </label>
      }
    >
      <p className="quiet small inset">
        Better by: the gain over the best model at that time. Above 0 is always better.
      </p>
      <Table caption="Every idea on this dataset" columns={columns} rows={shown} id={(one) => one.run_id + one.name} />
    </Card>
  );
}

const KINDS = ["hypothesis", "result", "decision"];

function Notebook({ base }: { base: string }) {
  const [words, setWords] = useState("");
  const [kind, setKind] = useState("");
  const asked = useDeferredValue(words);
  const query = new URLSearchParams({ words: asked, ...(kind && { kind }) });
  const found = useApi<DatasetNotebook>(`${base}/notebook?${query}`, "later");
  return (
    <Card
      title="Notebook"
      side={
        <div className="filters">
          <input
            type="search"
            placeholder="Words to look for"
            aria-label="Words to look for"
            value={words}
            onChange={(event) => setWords(event.target.value)}
          />
          <select aria-label="Kind of entry" value={kind} onChange={(event) => setKind(event.target.value)}>
            <option value="">All kinds</option>
            {KINDS.map((one) => (
              <option key={one} value={one}>
                {capital(one)}
              </option>
            ))}
          </select>
        </div>
      }
    >
      <Loading of={found}>
        {(data) => (
          <>
            <p className="quiet small">
              {data.total > data.entries.length
                ? `The newest ${data.entries.length} of ${count(data.total, "entry", "entries")}.`
                : count(data.total, "entry", "entries")}
            </p>
            <Entries entries={data.entries} />
          </>
        )}
      </Loading>
    </Card>
  );
}
