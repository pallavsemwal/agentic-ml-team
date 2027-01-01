import {
  Ban, Check, Circle, CircleHelp, Crown, Flag, Hand, LoaderCircle, Minus, Repeat2, RotateCcw, X,
} from "lucide-react";
import { type KeyboardEvent, type ReactNode, useId, useState } from "react";
import { Link } from "react-router";
import type { ApiError } from "../api";
import { capital } from "../format";
import looks from "../looks.json";

const ICONS = {
  check: Check, crown: Crown, minus: Minus, help: CircleHelp, circle: Circle, repeat: Repeat2,
  cross: X, block: Ban, hand: Hand, flag: Flag, run: LoaderCircle, retest: RotateCcw,
};
type Icon = keyof typeof ICONS;
const LOOKS: Record<string, string[] | undefined> = looks;

/** One icon and one tone for each state, everywhere. */
export function look(state: string): { icon: Icon; tone: string } {
  const [icon = "circle", tone = "flat"] = LOOKS[state] ?? [];
  return { icon: icon as Icon, tone };
}

export function StateIcon({ state }: { state: string }) {
  const { icon, tone } = look(state);
  const Drawn = ICONS[icon];
  return <Drawn className={`icon tone-${tone} ${icon === "run" ? "spins" : ""}`} aria-hidden />;
}

export function Badge({ state, text }: { state: string; text?: string }) {
  return (
    <span className={`badge tone-${look(state).tone}`}>
      <StateIcon state={state} />
      {capital(text ?? state)}
    </span>
  );
}

export function Card(props: {
  title?: ReactNode;
  side?: ReactNode;
  children: ReactNode;
  className?: string;
  flush?: boolean;
}) {
  const id = useId();
  return (
    <section
      className={`card ${props.flush ? "flush" : ""} ${props.className ?? ""}`}
      aria-labelledby={props.title ? id : undefined}
    >
      {props.title && (
        <header className="card-head">
          <h2 id={id}>{props.title}</h2>
          {props.side}
        </header>
      )}
      {props.children}
    </section>
  );
}

export function Stats({ children }: { children: ReactNode }) {
  return <dl className="stats">{children}</dl>;
}

export function Stat({ name, value, note }: { name: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="stat">
      <dt>{name}</dt>
      <dd>
        <span className="stat-value">{value}</span>
        {note && <span className="stat-note">{note}</span>}
      </dd>
    </div>
  );
}

export function Facts({ facts }: { facts: [string, ReactNode][] }) {
  return (
    <dl className="facts">
      {facts.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** What there is nothing of, and why. */
export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

export function NotRecorded({ what }: { what?: string }) {
  return <span className="quiet nowrap">{what ? `${what}: not recorded` : "Not recorded"}</span>;
}

export function Notice({ tone, children }: { tone: string; children: ReactNode }) {
  return (
    <div className={`notice tone-${tone}`} role={tone === "bad" ? "alert" : undefined}>
      {children}
    </div>
  );
}

/** Text of an agent, a job or a brief. It is never drawn as HTML or Markdown. */
export function Said({ children, mono }: { children: string; mono?: boolean }) {
  return <div className={mono ? "said mono" : "said"}>{children}</div>;
}

export function Log({ text, cut }: { text: string; cut?: boolean }) {
  return (
    <>
      {cut && <p className="quiet small">Only its end is shown.</p>}
      <pre className="log" tabIndex={0}>
        {text}
      </pre>
    </>
  );
}

/** A unified diff as it was recorded. */
export function Patch({ text }: { text: string }) {
  if (!text.trim()) return <Empty>It changed nothing.</Empty>;
  return (
    <pre className="log patch" tabIndex={0}>
      {text.split("\n").map((line, at) => (
        <span key={at} className={patchClass(line)}>
          {line}
          {"\n"}
        </span>
      ))}
    </pre>
  );
}

function patchClass(line: string): string | undefined {
  if (/^(---|\+\+\+) /.test(line)) return "patch-file";
  if (line.startsWith("@@")) return "patch-at";
  if (line.startsWith("+")) return "patch-new";
  if (line.startsWith("-")) return "patch-old";
  return undefined;
}

export function More({ title, children }: { title: ReactNode; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="more" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>{title}</summary>
      {open && <div className="more-body">{children}</div>}
    </details>
  );
}

/** What is there while an answer is on its way, or instead of it. */
export function Loading<T>(props: {
  of: { data: T | undefined; error: ApiError | null };
  children: (data: T) => ReactNode;
}) {
  const { data, error } = props.of;
  return (
    <>
      {error && <Notice tone="bad">{error.message}</Notice>}
      {data !== undefined ? (
        props.children(data)
      ) : error ? null : (
        <div className="loading" role="status">
          <LoaderCircle className="icon spins" aria-hidden /> Loading
        </div>
      )}
    </>
  );
}

export type Column<Row> = {
  name: string;
  cell: (row: Row) => ReactNode;
  right?: boolean;
  wide?: boolean;
};

export function Table<Row>(props: {
  columns: Column<Row>[];
  rows: Row[];
  id: (row: Row) => string | number;
  caption: string;
}) {
  return (
    <div className="table-box" tabIndex={0} role="region" aria-label={props.caption}>
      <table>
        <caption className="unseen">{props.caption}</caption>
        <thead>
          <tr>
            {props.columns.map((column) => (
              <th key={column.name} scope="col" className={column.right ? "right" : undefined}>
                {column.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {props.rows.map((row) => (
            <tr key={props.id(row)}>
              {props.columns.map((column) => (
                <td
                  key={column.name}
                  className={`${column.right ? "right" : ""} ${column.wide ? "wide" : ""}`}
                >
                  {column.cell(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Tabs whose choice is the caller's, so that it can be part of the address. */
export function Tabs(props: {
  tabs: { id: string; name: ReactNode }[];
  chosen: string;
  choose: (id: string) => void;
  label: string;
  children: ReactNode;
}) {
  const base = useId();
  const move = (event: KeyboardEvent) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const at = props.tabs.findIndex((tab) => tab.id === props.chosen);
    const next = props.tabs[(at + step + props.tabs.length) % props.tabs.length];
    if (!next) return;
    props.choose(next.id);
    document.getElementById(`${base}-${next.id}`)?.focus();
  };
  return (
    <div className="tabs">
      <div role="tablist" aria-label={props.label} onKeyDown={move}>
        {props.tabs.map((tab) => (
          <button
            key={tab.id}
            id={`${base}-${tab.id}`}
            type="button"
            role="tab"
            aria-selected={tab.id === props.chosen}
            aria-controls={`${base}-panel`}
            tabIndex={tab.id === props.chosen ? 0 : -1}
            onClick={() => props.choose(tab.id)}
          >
            {tab.name}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-${props.chosen}`}>
        {props.children}
      </div>
    </div>
  );
}

export const paths = {
  dataset: (name: string) => `/datasets/${encodeURIComponent(name)}`,
  version: (name: string, version: string) =>
    `/datasets/${encodeURIComponent(name)}/${encodeURIComponent(version)}`,
  run: (id: string) => `/runs/${id}`,
  try: (id: string, name: string) => `/runs/${id}/tries/${encodeURIComponent(name)}`,
};

export function TryLink({ run, name, text }: { run: string; name: string; text?: string }) {
  return (
    <Link className="strong" to={paths.try(run, name)}>
      {text ?? capital(name)}
    </Link>
  );
}
