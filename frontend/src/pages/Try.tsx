import { ArrowLeft, ArrowRight } from "lucide-react";
import { Suspense, lazy, useState } from "react";
import { Link, useParams } from "react-router";
import { useApi } from "../api";
import { Builds, Calls, Decision, Entries, Jobs, Picks, ReviewOf } from "../components/Details";
import { Head } from "../components/Head";
import { AssessmentCard, DuplicatesCard, PredictionCard } from "../components/Judged";
import { SpreadOf } from "../components/RunTabs";
import {
  Badge, Card, Empty, Facts, Loading, Notice, NotRecorded, Said, Stat, Stats, Table, TryLink, paths,
} from "../components/ui";
import { capital, count, gain, number, time, usd } from "../format";
import type { Code, CodeFile, DiffCheck, Proposal, Refusal, TryPage } from "../types";

const CodeDiff = lazy(() => import("../components/CodeDiff"));

export function TryView() {
  const { id = "", name = "" } = useParams();
  const found = useApi<TryPage>(`/runs/${id}/tries/${encodeURIComponent(name)}`, (data) =>
    data?.run.driven ? "soon" : "later",
  );
  return <Loading of={found}>{(page) => <Shown key={page.name} page={page} />}</Loading>;
}

function Shown({ page }: { page: TryPage }) {
  const { run, proposal, experiment, totals } = page;
  const state = proposal?.state ?? experiment?.status ?? "not tested";
  const title = capital(page.name);
  const ruling = page.rulings[0];
  const main = page.scores.find((one) => one.metric === page.metric.name);
  const others = page.scores.filter((one) => one !== main);
  const won = ruling?.gains.find((one) => one.metric === page.metric.name);
  const lost = ["rejected", "dropped", "failed", "invalid package", "undetermined"].some((one) => state.endsWith(one));
  return (
    <>
      <Head
        trail={[
          { name: "Datasets", to: "/" },
          { name: run.dataset, to: paths.dataset(run.dataset) },
          { name: run.version, to: paths.version(run.dataset, run.version) },
          { name: `Run ${run.id.slice(0, 8)}`, to: paths.run(run.id) },
        ]}
        name={title}
        title={
          <>
            {title} <Badge state={state} />
          </>
        }
        side={
          <nav className="buttons" aria-label="Other tries">
            {page.previous && (
              <Link className="button" to={paths.try(run.id, page.previous)}>
                <ArrowLeft className="icon" aria-hidden /> {capital(page.previous)}
              </Link>
            )}
            {page.next && (
              <Link className="button" to={paths.try(run.id, page.next)}>
                {capital(page.next)} <ArrowRight className="icon" aria-hidden />
              </Link>
            )}
          </nav>
        }
      >
        <p className="lead">{proposal?.hypothesis ?? experiment?.hypothesis}</p>
        {experiment && (
          <Stats>
            {proposal && (
              <Stat
                name="Better by"
                value={gain(won?.mean)}
                note={won ? `${page.metric.label}, ± ${number(won.se)}` : "not decided"}
              />
            )}
            <Stat
              name={page.metric.label}
              value={number(main?.value)}
              note={main?.champion != null ? `champion ${number(main.champion)}` : undefined}
            />
            {others.map((one) => (
              <Stat
                key={one.metric}
                name={one.label}
                value={number(one.value)}
                note={one.champion === null ? undefined : `champion ${number(one.champion)}`}
              />
            ))}
            <Stat name="Cost" value={usd(totals.compute_usd + totals.agents_usd)} note={`${usd(totals.compute_usd)} compute`} />
            <Stat name="Job time" value={totals.jobs ? time(totals.jobs_s) : "–"} note={count(totals.jobs, "job")} />
            <Stat
              name="Retries"
              value={totals.retries}
              note={`${count(totals.repairs, "code repair")}`}
            />
            <Stat name="Ran on" value={totals.where.length ? capital(totals.where.join(", ")) : "–"} />
          </Stats>
        )}
      </Head>
      {proposal?.refusal && <RefusalCard of={proposal.refusal} />}
      {proposal?.let_through && <LetThroughCard of={proposal.let_through} />}
      <div className="try-top">
        <div className="stack">
          {proposal ? <ProposalCard run={run.id} of={proposal} /> : <BaselineCard page={page} />}
          {page.rulings.map((one) => (
            <Card
              key={one.round}
              title={one.nomination ? "The decision on its nomination" : "The decision"}
              side={<span className="quiet">Round {one.round}</span>}
            >
              {one.explained ? <Decision of={one.explained} /> : <Said>{one.summary}</Said>}
            </Card>
          ))}
        </div>
        {proposal && (
          <div className="stack">
            <AssessmentCard of={proposal.assessment} lost={lost} run={run.id} />
            <PredictionCard of={proposal.prediction} />
            <DuplicatesCard of={proposal.duplicates} />
          </div>
        )}
      </div>
      <CodeCard run={run.id} name={page.name} live={run.driven} />
      {page.spread && (
        <Card title="On each fold">
          <SpreadOf of={page.spread} />
        </Card>
      )}
      <Card title="Where it ran, and how long" flush>
        <Jobs run={run.id} jobs={page.jobs} metrics={page.scores.map((one) => ({ name: one.metric, label: one.label })).filter((one) => page.jobs.some((job) => job.scores[one.name] !== undefined))} />
      </Card>
      <div className="halves">
        <Card title="Errors and retries">
          {page.errors.length ? (
            <ul className="stack">
              {page.errors.map((one, at) => (
                <li key={at}>
                  <p>
                    <strong>{one.what}</strong>
                  </p>
                  <Said mono>{one.detail}</Said>
                </li>
              ))}
            </ul>
          ) : (
            <Empty>Nothing went wrong.</Empty>
          )}
          <h3>The engineer's tries at the code</h3>
          <Builds builds={page.builds} />
        </Card>
        <Card title="The critic's review">
          {page.review ? <ReviewOf review={page.review} /> : <Empty>The critic did not review it.</Empty>}
        </Card>
      </div>
      <Card title="In the notebook">
        <Entries entries={page.notebook} />
      </Card>
      {page.picks.length > 0 && (
        <Card title="Why it was picked">
          {page.picks.map((one) => (
            <div key={one.round}>
              <h3>Round {one.round}</h3>
              <Picks run={run.id} picks={one.picks} />
            </div>
          ))}
        </Card>
      )}
      <Card title="What the engineer and the critic were asked" side={<span className="quiet">{usd(totals.agents_usd)}</span>}>
        <Calls run={run.id} calls={page.calls} />
      </Card>
    </>
  );
}

function ProposalCard({ run, of }: { run: string; of: Proposal }) {
  const facts: [string, React.ReactNode][] = [
    ["Kind of change", capital(of.type.replaceAll("_", " "))],
    ["Builds on", <TryLink key="on" run={run} name={of.builds_on} />],
    ["Round", of.round],
    ["Allowed to cost", `at most ${usd(of.max_cost_usd)}`],
    ...(of.finding_ids.length ? [
          [
            "Aims at groups",
            <Link key="groups" to={`${paths.run(run)}?view=groups`}>
              {of.finding_ids.join(", ")}
            </Link>,
          ] as [string, React.ReactNode],
        ] : []),
    ...(of.gated_actions.length ? [["Needs your approval for", of.gated_actions.join(", ")] as [string, string]] : []),
  ];
  return (
    <Card title="The proposed method">
      {Object.entries(of.change).map(([name, value]) => (
        <div key={name}>
          <h3>{capital(name)}</h3>
          <Said>{value ?? ""}</Said>
        </div>
      ))}
      <Facts facts={facts} />
      {of.settings.length > 0 && (
        <Table
          caption="Settings that it changes"
          columns={[
            { name: "Setting", cell: (one) => capital(one.name) },
            { name: "Before", cell: (one) => one.before },
            { name: "After", cell: (one) => one.after },
          ]}
          rows={of.settings}
          id={(one) => one.name}
        />
      )}
      {of.reason && (
        <>
          <h3>Why the proposer expects it to help</h3>
          <Said>{of.reason}</Said>
        </>
      )}
      {of.disproof && (
        <>
          <h3>What would prove it wrong</h3>
          <Said>{of.disproof}</Said>
        </>
      )}
      {of.competing_explanation && (
        <>
          <h3>Another explanation</h3>
          <Said>{of.competing_explanation}</Said>
        </>
      )}
    </Card>
  );
}

function BaselineCard({ page }: { page: TryPage }) {
  const one = page.experiment;
  return (
    <Card title="The baseline">
      <p>Every try starts from it or from a champion, and has to beat it.</p>
      <Facts
        facts={[
          ["Status", one ? `${capital(one.status)}: ${one.meaning}` : <NotRecorded />],
          ["Package", one?.package ? <span className="mono">{one.package}</span> : <NotRecorded />],
          ["Code version", one?.code_commit ? <span className="mono">{one.code_commit}</span> : <NotRecorded />],
        ]}
      />
    </Card>
  );
}

function RefusalCard({ of }: { of: Refusal }) {
  return (
    <Card title="Refused as a repeat" className="attention">
      {of.summary && <Said>{of.summary}</Said>}
      {of.because && <Said>{`Why it counts as the same: ${of.because}`}</Said>}
      {of.earlier ? (
        <div className="block">
          <p>
            It repeats <TryLink run={of.earlier.run_id} name={of.earlier.name} /> of{" "}
            {of.earlier.same_campaign ? (
              "this campaign"
            ) : (
              <>
                an earlier campaign, <Link to={paths.run(of.earlier.run_id)}>run {of.earlier.run_id.slice(0, 8)}</Link>
              </>
            )}{" "}
            <Badge state={of.earlier.status} />
          </p>
          <Said>{of.earlier.hypothesis}</Said>
          <p>{of.earlier.result ?? `Its result: ${of.earlier.meaning}.`}</p>
        </div>
      ) : (
        of.repeats && <p>It repeats {of.repeats}.</p>
      )}
      {Object.keys(of.more).length > 0 && (
        <Facts facts={Object.entries(of.more).map(([name, value]) => [capital(name), value])} />
      )}
    </Card>
  );
}

function LetThroughCard({ of }: { of: NonNullable<Proposal["let_through"]> }) {
  return (
    <Card title="Tried before, and let through">
      <p>
        It repeats an idea that did not help in an earlier campaign
        {of.run_id && of.proposal && (
          <>
            : <TryLink run={of.run_id} name={of.proposal} /> of{" "}
            <Link to={paths.run(of.run_id)}>run {of.run_id.slice(0, 8)}</Link>
          </>
        )}
        .
      </p>
      {of.result && <Said>{`How that ended: ${of.result}`}</Said>}
      {of.because && <Said>{`Why it counts as the same: ${of.because}`}</Said>}
      <Said>{`What it says is different: ${of.different ?? "not recorded"}`}</Said>
    </Card>
  );
}

function checkSaid(check: DiffCheck): React.ReactNode {
  if (!check.recorded) return <NotRecorded what="Diff check" />;
  if (!check.checked) return <Badge state="cannot tell" text="The diff check itself failed" />;
  if (check.flagged) return <Badge state="concern" text={`${count(check.flagged, "place")} outside the idea`} />;
  return <Badge state="clear" text="Diff check: nothing outside the idea" />;
}

/** Settings are kept on one line, so they are laid out to be compared. Flags are for the lines as
 * they are kept, so a flagged file stays as it is. */
function laidOut(file: CodeFile): CodeFile {
  if (!file.name.endsWith(".json") || file.flags.length) return file;
  try {
    const lay = (text: string | null) => text && JSON.stringify(JSON.parse(text), null, 2);
    const [before, after] = [lay(file.before), lay(file.after)];
    return { ...file, before, after, changed: file.changed && before !== after };
  } catch {
    return file;
  }
}

/** The file to read first: a flagged one, or else the code that changed. */
function first(files: CodeFile[]): CodeFile | undefined {
  return (
    files.find((one) => one.flags.length) ??
    files.find((one) => one.changed && one.name.endsWith(".py")) ??
    files.find((one) => one.changed) ??
    files[0]
  );
}

/** The change from what it was built on, or from another model of the run. */
function CodeCard({ run, name, live }: { run: string; name: string; live: boolean }) {
  const [against, setAgainst] = useState("");
  const [chosen, setChosen] = useState<string | null>(null);
  const [whole, setWhole] = useState(false);
  const query = against && `?against=${against}`;
  const found = useApi<Code>(`/runs/${run}/tries/${encodeURIComponent(name)}/code${query}`, live ? "later" : false);
  return (
    <Card title={name === "baseline" ? "Its code" : "The code, and what changed"} side={name !== "baseline" && found.data && checkSaid(found.data.check)} flush>
      <Loading of={found}>
        {(code) => {
          const files = code.files.map(laidOut);
          const file = files.find((one) => one.name === chosen) ?? first(files);
          return (
            <>
              {code.problem && (
                <div className="inset">
                  <Notice tone="flat">{code.problem}</Notice>
                </div>
              )}
              {code.check.problem && (
                <div className="inset">
                  <Notice tone="warn">{`The diff check could not finish: ${code.check.problem}`}</Notice>
                </div>
              )}
              {file && (
                <>
                  <div className="code-bar">
                    <div className="choices" role="group" aria-label="Which file">
                      {files.map((one) => (
                        <button key={one.name} type="button" aria-pressed={one === file} onClick={() => setChosen(one.name)}>
                          {one.name}
                          {one.flags.length > 0 && <span className="count tone-warn">{one.flags.length}</span>}
                          {!one.changed && name !== "baseline" && (
                            <>
                              {" "}
                              <span className="quiet">same</span>
                            </>
                          )}
                        </button>
                      ))}
                    </div>
                    {name !== "baseline" && (
                      <div className="filters">
                        {code.options.length > 0 && (
                          <label>
                            Compare with{" "}
                            <select value={against || (code.against ?? "")} onChange={(event) => setAgainst(event.target.value)}>
                              {code.options.map((one) => (
                                <option key={one.id} value={one.id}>
                                  {one.name}
                                </option>
                              ))}
                            </select>
                          </label>
                        )}
                        <div className="choices" role="group" aria-label="What to show">
                          <button type="button" aria-pressed={!whole} onClick={() => setWhole(false)}>
                            Changes
                          </button>
                          <button type="button" aria-pressed={whole} onClick={() => setWhole(true)}>
                            Final code
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                  <Suspense fallback={<p className="inset quiet">Loading the code view</p>}>
                    <CodeDiff file={file} whole={whole || code.against === null} />
                  </Suspense>
                </>
              )}
            </>
          );
        }}
      </Loading>
    </Card>
  );
}
