// The pieces that both a step of the graph and a try show.
import { useState } from "react";
import { useApi } from "../api";
import { capital, count, day, number, time, usd } from "../format";
import type {
  BuildTry, Call, CallTexts, Entry, Explained, Job, Log as LogText, Pick, Review,
} from "../types";
import {
  Badge, type Column, Empty, Loading, Log, More, Patch, Said, Table, TryLink,
} from "./ui";

export function Calls({ run, calls }: { run: string; calls: Call[] }) {
  if (!calls.length) return <Empty>No agent was asked.</Empty>;
  return (
    <ul className="stack">
      {calls.map((call) => (
        <li key={call.id}>
          <More
            title={
              <span className="call">
                <Badge state={call.status} />
                <strong>{capital(call.agent)}</strong>
                <span className="quiet">
                  {call.model}, {time(call.seconds)}, {usd(call.cost_usd)}
                  {call.number > 1 && `, try ${call.number}`}
                </span>
              </span>
            }
          >
            {call.problem && <Said mono>{call.problem}</Said>}
            <Texts run={run} call={call} />
          </More>
        </li>
      ))}
    </ul>
  );
}

function Texts({ run, call }: { run: string; call: Call }) {
  const found = useApi<CallTexts>(`/runs/${run}/calls/${call.id}`, false);
  const [shown, setShown] = useState<"reply" | "prompt" | "reasoning" | "reply_schema">("reply");
  const names = { reply: "Reply", prompt: "Prompt", reasoning: "Reasoning", reply_schema: "Reply format" };
  return (
    <>
      <p className="quiet small">
        {call.input_tokens?.toLocaleString("en") ?? "–"} tokens read,{" "}
        {call.output_tokens?.toLocaleString("en") ?? "–"} written. Started {day(call.started)}.
      </p>
      <div className="choices" role="group" aria-label="Which text">
        {(Object.keys(names) as (keyof typeof names)[]).map((one) => (
          <button key={one} type="button" aria-pressed={one === shown} onClick={() => setShown(one)}>
            {names[one]}
          </button>
        ))}
      </div>
      <Loading of={found}>
        {(texts) => <Log text={texts[shown] ?? `There is no ${names[shown].toLowerCase()}.`} />}
      </Loading>
    </>
  );
}

export function Entries({ entries, run }: { entries: (Entry & { run_id?: string; try_name?: string; run_key?: string })[]; run?: string }) {
  if (!entries.length) return <Empty>The notebook has no entry here.</Empty>;
  return (
    <ol className="entries">
      {entries.map((entry) => (
        <li key={entry.id} className={entry.judgement ? "judgement" : undefined}>
          <header>
            <span className="kind">{entry.judgement ? "judgement" : entry.kind.toLowerCase()}</span>
            <span>{entry.step.replaceAll("_", " ")}</span>
            {entry.status && <Badge state={entry.status} />}
            {entry.guess && <span className="guess-tag">Guess, may be wrong</span>}
            {entry.try_name && (entry.run_id ?? run) && (
              <TryLink run={entry.run_id ?? run ?? ""} name={entry.try_name} />
            )}
            <time className="quiet">{day(entry.at)}</time>
          </header>
          <Said>{entry.summary}</Said>
          {entry.private_note && <Said>{`Not shown to agents: ${entry.private_note}`}</Said>}
          {entry.details && (
            <More title="Details">
              <Log text={entry.details} />
            </More>
          )}
        </li>
      ))}
    </ol>
  );
}

export function Decision({ of }: { of: Explained }) {
  const columns: Column<Explained["checks"][number]>[] = [
    { name: "Check", cell: (check) => check.name, wide: true },
    { name: "Measured", cell: (check) => check.measured },
    { name: "Needed", cell: (check) => check.needed },
    {
      name: "Result",
      cell: (check) => (
        <Badge
          state={check.passed === null ? "not tested" : check.passed ? "done" : "rejected"}
          text={check.passed === null ? "not checked" : check.passed ? "passed" : "not passed"}
        />
      ),
    },
  ];
  return (
    <>
      <p className="lead">{of.headline}</p>
      {of.checks.length > 0 && (
        <Table caption="Checks of the acceptance rule" columns={columns} rows={of.checks} id={(check) => check.name} />
      )}
    </>
  );
}

export function Builds({ builds }: { builds: BuildTry[] }) {
  if (!builds.length) return <Empty>No code was written.</Empty>;
  return (
    <ul className="stack">
      {builds.map((build) => (
        <li key={build.attempt_id}>
          <More
            title={
              <span className="call">
                <Badge state={build.status} />
                <strong>Try {build.number}</strong>
              </span>
            }
          >
            <Said>{build.summary}</Said>
            {build.problem && (
              <>
                <h3>What went wrong</h3>
                <Said mono>{build.problem}</Said>
              </>
            )}
            {build.fix !== null && (
              <>
                <h3>{build.after_a_failure ? "The fix, from the try before" : "Change from the try before"}</h3>
                <Patch text={build.fix} />
              </>
            )}
            <h3>Change from the code it started from</h3>
            <Patch text={build.diff} />
          </More>
        </li>
      ))}
    </ul>
  );
}

export function ReviewOf({ review }: { review: Review }) {
  return (
    <>
      <dl className="answers">
        {review.answers.map((one) => (
          <div key={one.title}>
            <dt>
              {one.title} <Badge state={one.answer} />
            </dt>
            <dd>
              <span className="quiet">{one.question}</span>
              <Said>{one.reason}</Said>
            </dd>
          </div>
        ))}
      </dl>
      {review.concerns.map((one, at) => (
        <div key={at} className="concern">
          <Badge state="concern" text={`${one.kind}, ${one.severity}`} />
          <Said>{one.what}</Said>
          {one.quote && <Said mono>{one.quote}</Said>}
        </div>
      ))}
    </>
  );
}

export function Picks({ run, picks }: { run: string; picks: Pick[] }) {
  return (
    <ul className="plain-list">
      {picks.map((pick) => (
        <li key={pick.who}>
          <p>
            <strong>{pick.who}</strong>{" "}
            {pick.proposal === null ? "picked nothing" : (
              <>
                {pick.nominates ? "nominated" : "picked"} <TryLink run={run} name={pick.proposal} />
              </>
            )}
          </p>
          <Said>{pick.reason}</Said>
        </li>
      ))}
    </ul>
  );
}

/** A run's jobs, or those of one try. Each has its log a click away. */
export function Jobs({ run, jobs, metrics }: { run: string; jobs: Job[]; metrics: { name: string; label: string }[] }) {
  const [log, setLog] = useState<Job | null>(null);
  if (!jobs.length) return <Empty>No job has been sent to a worker.</Empty>;
  const columns: Column<Job>[] = [
    { name: "Job", cell: (job) => capital(job.what) },
    { name: "Seed", cell: (job) => job.seed ?? "–", right: true },
    { name: "Fold", cell: (job) => job.fold ?? "–", right: true },
    { name: "Attempt", cell: (job) => job.number, right: true },
    {
      name: "State",
      cell: (job) => (
        <>
          <Badge state={job.state} />
          {job.cut_off && <span className="quiet small"> cut off by the time limit</span>}
        </>
      ),
    },
    ...metrics.map((metric): Column<Job> => ({
      name: metric.label, cell: (job) => number(job.scores[metric.name]), right: true,
    })),
    { name: "Where", cell: (job) => <span className="nowrap">{job.where}</span> },
    { name: "Took", cell: (job) => time(job.seconds), right: true },
    { name: "GPU", cell: (job) => time(job.gpu_s), right: true },
    { name: "Cost", cell: (job) => usd(job.cost_usd), right: true },
    {
      name: "Log",
      cell: (job) => (
        <button type="button" className="link" onClick={() => setLog(job === log ? null : job)}>
          {job === log ? "Hide" : "Show"}
        </button>
      ),
    },
  ];
  return (
    <>
      <Table caption={count(jobs.length, "job")} columns={columns} rows={jobs} id={(job) => job.attempt_id} />
      {log && (
        <div className="below-table">
          <h3>
            Log of {log.what}
            {log.fold !== null && ` ${log.fold}, seed ${log.seed}`}, attempt {log.number}
          </h3>
          {log.reason && <Said mono>{log.reason}</Said>}
          <JobLog run={run} attempt={log.attempt_id} />
        </div>
      )}
    </>
  );
}

function JobLog({ run, attempt }: { run: string; attempt: string }) {
  const found = useApi<LogText>(`/runs/${run}/jobs/${attempt}/log`);
  return <Loading of={found}>{(log) => <Log {...log} />}</Loading>;
}
