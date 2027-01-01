import { useCallback } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { useApi } from "../api";
import { RunActions } from "../components/Actions";
import { AgentGraph } from "../components/AgentGraph";
import { Chart } from "../components/Chart";
import { Head } from "../components/Head";
import { StatusBadge } from "../components/Judged";
import { NodePanel } from "../components/NodePanel";
import { Waiting } from "../components/Requests";
import { LiveLog, RunTabs } from "../components/RunTabs";
import {
  Badge, Card, type Column, Empty, Loading, More, Notice, Said, Stat, Stats, Table, TryLink, paths,
} from "../components/ui";
import { capital, count, day, gain, number, time, tryName, usd } from "../format";
import type { Idea, Item, RunPage } from "../types";

export function RunView() {
  const { id = "" } = useParams();
  const found = useApi<RunPage>(`/runs/${id}`, (data) => (data?.run.driven ? "soon" : "later"));
  return (
    <Loading of={found}>
      {(page) => <Shown page={page} />}
    </Loading>
  );
}

function Shown({ page }: { page: RunPage }) {
  const { run, now } = page;
  const score = page.metric.label;
  return (
    <>
      <Head
        trail={[
          { name: "Datasets", to: "/" },
          { name: run.dataset, to: paths.dataset(run.dataset) },
          { name: run.version, to: paths.version(run.dataset, run.version) },
        ]}
        name={`Run ${run.id.slice(0, 8)}`}
        title={
          <>
            Run <span className="mono">{run.id.slice(0, 8)}</span> <Badge state={run.state} text={run.status} />
          </>
        }
        side={<RunActions run={run} rounds={page.rounds.length} />}
      >
        {page.headline && <p className="lead">{page.headline}</p>}
        <p className="quiet small">
          <span className="mono">{run.run_key}</span>. Started {day(run.started)}, attempt {run.attempt}.
        </p>
        <Stats>
          <Stat name="Baseline" value={number(run.score?.value)} note={run.score?.label ?? "not scored"} />
          <Stat
            name="Best model"
            value={page.champion === null ? "–" : page.champion === 1 ? "Baseline" : `Champion ${page.champion}`}
          />
          <Stat name="Rounds" value={page.rounds.length} note={`${page.accepted} of ${page.ruled} accepted`} />
          <Stat name="Spent" value={usd(run.cost_usd)} note={`of ${usd(run.budget_usd)}`} />
          <Stat name="Trains on" value={run.trains_on ?? "–"} note={run.trains_on ? undefined : "not recorded"} />
        </Stats>
        <More title="The brief">
          <Said>{run.brief}</Said>
        </More>
      </Head>
      {run.problem && <Notice tone="bad">{run.problem}</Notice>}
      {page.reused && <Notice tone="flat">{page.reused}</Notice>}
      {page.cut_off && <Notice tone="warn">{page.cut_off}</Notice>}
      {page.waiting.length > 0 && (
        <Card title="Waiting for you" className="attention">
          {page.waiting.map((request) => (
            <Waiting key={request.id} request={request} />
          ))}
        </Card>
      )}
      {now && (
        <Card
          className="running"
          title={`${now.title}${now.round ? `, round ${now.round}` : ""}`}
          side={<span className="quiet">{now.seconds === null ? "" : `for ${time(now.seconds)}`}</span>}
        >
          <p>{now.doing}</p>
          <div className="halves">
            <div>
              <h3>Latest events</h3>
              {page.activity.length ? (
                <ol className="activity">
                  {page.activity.map((event, at) => (
                    <li key={at}>
                      <time className="quiet">{day(event.at)}</time> {event.text}
                    </li>
                  ))}
                </ol>
              ) : (
                <Empty>Nothing has happened yet.</Empty>
              )}
            </div>
            <div>
              <h3>Live log</h3>
              <LiveLog run={run.id} live />
            </div>
          </div>
        </Card>
      )}
      <Rounds page={page} />
      {page.ended && <Notice tone="flat">{`The campaign ended: ${page.ended}`}</Notice>}
      <Tried page={page} score={score} />
      <Rest page={page} />
    </>
  );
}

/** One round at a time, newest first. Which one and which step are in the address. */
function Rounds({ page }: { page: RunPage }) {
  const [search, setSearch] = useSearchParams();
  const newest = page.rounds[0]?.number ?? 0;
  const asked = Number(search.get("round") ?? newest);
  const shown = page.rounds.find((one) => one.number === asked);
  const number = shown?.number ?? 0;
  const graph = shown?.graph ?? page.setup;
  const step = search.get("step");
  const change = useCallback(
    (to: Record<string, string | null>) =>
      setSearch(
        (before) => {
          for (const [name, value] of Object.entries(to)) {
            if (value === null) before.delete(name);
            else before.set(name, value);
          }
          return before;
        },
        { replace: true, preventScrollReset: true },
      ),
    [setSearch],
  );
  const choose = useCallback((name: string) => change({ step: name }), [change]);
  const numbers = [...page.rounds.map((one) => one.number).reverse()];
  return (
    <Card
      title={number ? `Round ${number}` : "Before the rounds"}
      side={
        <div className="choices" role="group" aria-label="Which round">
          {[0, ...numbers].map((one) => (
            <button
              key={one}
              type="button"
              aria-pressed={one === number}
              onClick={() => change({ round: String(one), step: null })}
            >
              {one === 0 ? "Setup" : one}
            </button>
          ))}
        </div>
      }
    >
      {shown && (
        <p>
          {shown.proposal ? (
            <>
              {shown.nomination ? "Nominated " : "Tried "}
              <TryLink run={page.run.id} name={shown.proposal} />: {shown.hypothesis}{" "}
            </>
          ) : (
            "No idea was picked in it. "
          )}
          {shown.outcome && <Badge state={shown.outcome} />}
        </p>
      )}
      {shown?.headline && <p className="quiet">{shown.headline}</p>}
      {graph.nodes.length ? (
        <>
          <AgentGraph
            graph={graph}
            loops={number > 0}
            chosen={step}
            choose={choose}
            label={number ? `The agents of round ${number}` : "The steps before the rounds"}
          />
          {step ? (
            <NodePanel
              run={page.run.id}
              round={number}
              name={step}
              live={page.run.driven}
              close={() => change({ step: null })}
            />
          ) : (
            <p className="quiet small">Choose a step to read what it was asked, said and left.</p>
          )}
        </>
      ) : (
        <Empty>No step has run yet.</Empty>
      )}
    </Card>
  );
}

function Tried({ page, score }: { page: RunPage; score: string }) {
  const ideas = new Map(page.ideas.map((idea) => [idea.name, idea]));
  const columns: Column<Item>[] = [
    { name: "Round", cell: (item) => item.round ?? "–", right: true },
    {
      name: "Model",
      cell: (item) => {
        const name = tryName(item.name);
        return name ? <TryLink run={page.run.id} name={name} /> : item.name;
      },
    },
    { name: "Idea", cell: (item) => <span className="clamp">{item.idea ?? "–"}</span>, wide: true },
    { name: "Stage", cell: (item) => item.what },
    { name: "State", cell: (item) => <Badge state={item.state} /> },
    { name: score, cell: (item) => number(item.score), right: true },
    { name: "Better by", cell: (item) => gain(item.gain), right: true },
    { name: "Fits", cell: (item) => `${item.fits} of ${item.planned}`, right: true },
    {
      name: "Idea's status",
      cell: (item) =>
        ideas.has(item.name) ? <StatusBadge of={ideas.get(item.name)?.assessment ?? null} /> : "–",
    },
  ];
  const waiting = page.ideas.filter((idea) => ["not tested", "refused as a repeat"].includes(idea.state));
  return (
    <Card title="Tries" flush>
      {page.experiments.length ? (
        <Table caption="Tries of this run" columns={columns} rows={page.experiments} id={(item) => `${item.round}${item.name}${item.what}`} />
      ) : (
        <Empty>Nothing has been tried yet.</Empty>
      )}
      {page.chart && (
        <div className="inset">
          <Chart data={page.chart} />
        </div>
      )}
      {waiting.length > 0 && (
        <div className="inset">
          <More title={`${count(waiting.length, "idea")} that ${waiting.length === 1 ? "was" : "were"} not tried`}>
            <ul className="plain-list">
              {waiting.map((idea) => (
                <NotTried key={idea.name} run={page.run.id} idea={idea} />
              ))}
            </ul>
          </More>
        </div>
      )}
    </Card>
  );
}

function NotTried({ run, idea }: { run: string; idea: Idea }) {
  return (
    <li>
      <p>
        <TryLink run={run} name={idea.name} /> <Badge state={idea.state} />{" "}
        {idea.duplicates?.flagged && <Badge state="concern" text="flagged as a duplicate" />}{" "}
        <span className="quiet small">
          {capital(idea.type.replaceAll("_", " "))}, round {idea.round}
        </span>
      </p>
      <p>{idea.hypothesis}</p>
    </li>
  );
}

function Rest({ page }: { page: RunPage }) {
  const [search, setSearch] = useSearchParams();
  return (
    <>
      <RunTabs
        run={page.run.id}
        live={page.run.driven}
        problems={page.problems}
        chosen={search.get("view") ?? "scores"}
        choose={(view) =>
          setSearch(
            (before) => {
              before.set("view", view);
              return before;
            },
            { replace: true, preventScrollReset: true },
          )
        }
      />
      <p className="quiet small">
        <Link to={paths.dataset(page.run.dataset)}>All ideas on {page.run.dataset}</Link>
      </p>
    </>
  );
}
