import { type ReactNode, useEffect, useState } from "react";
import { useNavigate } from "react-router";
import { useApi, useOrder } from "../api";
import { gpu, usd } from "../format";
import type { Command, Run, Session } from "../types";
import { Dialog } from "./Dialog";
import { Notice, paths } from "./ui";

type Order = { path: string; body: Record<string, unknown> };

/** A button that asks before it does what it says. */
function Action(props: {
  name: string;
  title?: string;
  confirm?: string;
  warning?: ReactNode;
  danger?: boolean;
  primary?: boolean;
  typed?: string;
  off?: string | null;
  order: (typed: string) => Order;
  started?: (command: Command) => void;
  children?: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const [done, setDone] = useState(false);
  const order = useOrder<Command>();
  const close = () => {
    order.reset();
    setOpen(false);
  };
  return (
    <>
      <button
        type="button"
        className={props.primary ? "primary" : undefined}
        disabled={Boolean(props.off)}
        title={props.off ?? undefined}
        onClick={() => {
          setDone(false);
          setOpen(true);
        }}
      >
        {props.name}
      </button>
      {done && (
        <span className="toast" role="status">
          Started. Its output is under Commands.
        </span>
      )}
      {open && (
        <Dialog
          title={props.title ?? `${props.name}?`}
          confirm={props.confirm ?? props.name}
          warning={props.warning}
          danger={props.danger}
          typed={props.typed}
          busy={order.isPending}
          error={order.error}
          close={close}
          done={(typed) =>
            order.mutate(props.order(typed), {
              onSuccess: (command) => {
                close();
                setDone(true);
                props.started?.(command);
              },
            })
          }
        >
          {props.children}
        </Dialog>
      )}
    </>
  );
}

function Field({ name, note, children }: { name: string; note?: string; children: ReactNode }) {
  return (
    <label className="field">
      <span>{name}</span>
      {children}
      {note && <small>{note}</small>}
    </label>
  );
}

/** The data of a run: what is on this machine to pick from, or any other path typed in. */
function DataField(props: {
  session: Session | undefined;
  dataset?: string;
  value: string;
  change: (path: string) => void;
}) {
  const { session, dataset, value, change } = props;
  const known = session?.data ?? [];
  const match = known.find((one) => one.name === dataset)?.path;
  useEffect(() => {
    if (!value && match) change(match);
  }, [value, match, change]);
  return (
    <Field name="Data" note="A file or folder on this computer. Pick one that was found, or type its path.">
      <input
        list="known-data"
        value={value}
        onChange={(event) => change(event.target.value)}
        required
        spellCheck={false}
      />
      <datalist id="known-data">
        {known.map((one) => (
          <option key={one.path} value={one.path}>
            {one.name}
          </option>
        ))}
      </datalist>
    </Field>
  );
}

const useSession = () => useApi<Session>("/session", false).data;

function caps(session: Session | undefined): string {
  if (!session) return "";
  return ` It trains on ${gpu(session.gpu)}. Your caps are ${usd(session.run_cap_usd)} for a run and ${usd(session.month_cap_usd)} for a month.`;
}

export function StartRun() {
  const session = useSession();
  const [data, setData] = useState("");
  const [brief, setBrief] = useState("");
  const [refs, setRefs] = useState("");
  const [budget, setBudget] = useState("10");
  const [seed, setSeed] = useState("42");
  const [folder, setFolder] = useState("");
  return (
    <Action
      name="Start a run"
      title="Start a run"
      confirm="Start the run"
      primary
      warning={`A run asks paid models and may train on the GPU.${caps(session)}`}
      order={() => ({
        path: "/commands/run",
        body: {
          data,
          brief,
          refs: refs.split("\n").map((one) => one.trim()).filter(Boolean),
          budget_usd: budget,
          seed: Number(seed),
          package: folder || null,
          confirmed: true,
        },
      })}
    >
      <p className="quiet">
        Given the data and seed of a run that exists, it goes on with that run and makes no new one.
      </p>
      <DataField session={session} value={data} change={setData} />
      <Field name="Brief" note="The problem, in plain language.">
        <textarea value={brief} onChange={(event) => setBrief(event.target.value)} rows={4} required />
      </Field>
      <Field name="References (optional)" note="Repositories or papers, one on each line.">
        <textarea value={refs} onChange={(event) => setRefs(event.target.value)} rows={2} />
      </Field>
      <div className="field-row">
        <Field name="Budget, US dollars">
          <input type="number" min="0.01" step="0.01" value={budget} onChange={(event) => setBudget(event.target.value)} required />
        </Field>
        <Field name="Seed">
          <input type="number" min="0" step="1" value={seed} onChange={(event) => setSeed(event.target.value)} required />
        </Field>
      </div>
      <Field name="Model package (optional)" note="A folder that you built by hand, scored as the baseline.">
        <input value={folder} onChange={(event) => setFolder(event.target.value)} spellCheck={false} />
      </Field>
    </Action>
  );
}

export function FromBaseline({ run }: { run: Run }) {
  const session = useSession();
  const navigate = useNavigate();
  const [data, setData] = useState("");
  const [budget, setBudget] = useState(String(run.budget_usd));
  return (
    <Action
      name="New run from its baseline"
      title="Start a new run from this baseline?"
      confirm="Start the new run"
      warning="It makes a new run, which cannot be deleted. The finished baseline is copied, so nothing trains until you start a campaign."
      order={() => ({
        path: "/commands/run-from-baseline",
        body: { run_id: run.id, data, budget_usd: budget, confirmed: true },
      })}
      started={() => navigate(paths.version(run.dataset, run.version))}
    >
      <DataField session={session} dataset={run.dataset} value={data} change={setData} />
      <Field name="Budget, US dollars">
        <input type="number" min="0.01" step="0.01" value={budget} onChange={(event) => setBudget(event.target.value)} required />
      </Field>
    </Action>
  );
}

function Improve({ run, rounds }: { run: Run; rounds: number }) {
  const session = useSession();
  const [data, setData] = useState("");
  const [reviewed, setReviewed] = useState(false);
  const [descriptions, setDescriptions] = useState("");
  const name = rounds ? "Continue the campaign" : "Start a campaign";
  return (
    <Action
      name={name}
      primary
      off={run.driven ? "A command is running this run." : run.status.startsWith("succeeded") ? null : "The run must have succeeded first."}
      warning={`Agents propose changes and train them until the budget or the limits end it. It asks paid models and uses the GPU.${caps(session)} ${usd(run.cost_usd)} of this run's ${usd(run.budget_usd)} is spent.`}
      order={() => ({
        path: "/commands/improve",
        body: { run_id: run.id, data, reviewed, descriptions: descriptions || null, confirmed: true },
      })}
    >
      <DataField session={session} dataset={run.dataset} value={data} change={setData} />
      <Field name="Column descriptions (optional)" note="A file that says what each column is.">
        <input value={descriptions} onChange={(event) => setDescriptions(event.target.value)} spellCheck={false} />
      </Field>
      <label className="check">
        <input type="checkbox" checked={reviewed} onChange={(event) => setReviewed(event.target.checked)} />
        I have read the reviews of the campaigns so far
      </label>
    </Action>
  );
}

function Retry({ run }: { run: Run }) {
  const session = useSession();
  const [data, setData] = useState("");
  const seed = Number(/\/s(\d+)\//.exec(run.run_key)?.[1] ?? 42);
  return (
    <Action
      name="Retry"
      title="Retry this run?"
      primary
      warning={`It asks paid models again and may train on the GPU. Finished steps are kept.${caps(session)}`}
      order={() => ({
        path: "/commands/run",
        body: {
          run_id: run.id, data, brief: run.brief, seed, budget_usd: run.budget_usd, retry: true, confirmed: true,
        },
      })}
    >
      <DataField session={session} dataset={run.dataset} value={data} change={setData} />
    </Action>
  );
}

function FinalTest({ run }: { run: Run }) {
  const session = useSession();
  const [data, setData] = useState("");
  const [others, setOthers] = useState("");
  return (
    <Action
      name="Final test"
      title="Score the champion on the sealed test set?"
      confirm="Open the test set"
      danger
      typed={run.run_key}
      off={run.driven ? "A command is running this run." : null}
      warning="The sealed test set opens only once for this data, for every run on it. That cannot be undone. mlteam still asks for your approval before it opens."
      order={(typed) => ({
        path: "/commands/final-test",
        body: {
          run_id: run.id,
          name: typed,
          with_runs: others.split(/\s+/).filter(Boolean),
          data: data || null,
        },
      })}
    >
      <DataField session={session} dataset={run.dataset} value={data} change={setData} />
      <Field name="Other runs to score with it (optional)" note="Their IDs, one on each line. They must be on the same data.">
        <textarea value={others} onChange={(event) => setOthers(event.target.value)} rows={2} spellCheck={false} />
      </Field>
    </Action>
  );
}

/** Everything that the user can do with a run. Each is an mlteam command with its own checks. */
export function RunActions({ run, rounds }: { run: Run; rounds: number }) {
  const session = useSession();
  const ended = ["failed", "cancelled"].some((state) => run.status.startsWith(state));
  return (
    <div className="buttons">
      {ended ? <Retry run={run} /> : <Improve run={run} rounds={rounds} />}
      {(run.driven || !/^(succeeded|failed|cancelled)/.test(run.status)) && (
        <Action
          name="Cancel"
          title="Cancel what runs now?"
          confirm="Cancel the run"
          danger
          warning="The job that runs now is stopped and its work is lost. What is finished is kept."
          order={() => ({ path: "/commands/cancel", body: { run_id: run.id, confirmed: true } })}
        />
      )}
      <FromBaseline run={run} />
      <Action
        name="Publish"
        title="Publish to MLflow?"
        off={session && !session.mlflow ? "MLflow is not set up: MLTEAM_MLFLOW_URL is empty." : null}
        order={() => ({ path: "/commands/publish", body: { run_id: run.id } })}
      >
        <Notice tone="flat">
          It copies the results of this run to MLflow. It changes nothing else and can be repeated.
        </Notice>
      </Action>
      <FinalTest run={run} />
    </div>
  );
}
