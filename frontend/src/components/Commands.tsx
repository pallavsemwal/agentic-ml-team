import { SquareTerminal, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { useApi, useOrder } from "../api";
import { count, day } from "../format";
import type { Command, Log as LogText } from "../types";
import { Dialog } from "./Dialog";
import { Badge, Empty, Loading, Log, paths } from "./ui";

/** What was started from the dashboard: how it goes, what it printed, and a button to stop it. */
export function CommandsButton() {
  const [open, setOpen] = useState(false);
  const found = useApi<{ commands: Command[] }>("/commands", (data) =>
    data?.commands.some((one) => one.state === "running") ? "soon" : "later",
  );
  const running = found.data?.commands.filter((one) => one.state === "running").length ?? 0;
  return (
    <>
      <button type="button" className="quiet-button" onClick={() => setOpen(true)} aria-haspopup="dialog">
        <SquareTerminal className="icon" aria-hidden />
        <span className="wide-only">Commands</span>
        {running > 0 && <span className="count tone-run">{running}</span>}
      </button>
      {open && (
        <Drawer title="Commands" close={() => setOpen(false)}>
          <p className="quiet">
            What was started from here. Each goes on if you close this page or stop mlteam ui.
          </p>
          <Loading of={found}>
            {({ commands }) =>
              commands.length ? (
                <ul className="commands">
                  {commands.map((one) => (
                    <One key={one.id} command={one} />
                  ))}
                </ul>
              ) : (
                <Empty>Nothing has been started from the dashboard yet.</Empty>
              )
            }
          </Loading>
        </Drawer>
      )}
    </>
  );
}

function One({ command }: { command: Command }) {
  const running = command.state === "running";
  const [open, setOpen] = useState(running);
  const [asking, setAsking] = useState(false);
  const order = useOrder<{ said: string }>();
  return (
    <li>
      <header>
        <strong>mlteam {command.name}</strong>
        <Badge state={command.state} />
      </header>
      <p className="quiet small">
        {day(command.started)}
        {command.run_id && (
          <>
            , <Link to={paths.run(command.run_id)}>run {command.run_id.slice(0, 8)}</Link>
          </>
        )}
        {command.state === "failed" && `, ended with code ${command.exit_code}`}
        {command.state === "lost" && ", its process ended without saying how"}
      </p>
      <div className="buttons">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide its output" : "Show its output"}
        </button>
        {running && (
          <button type="button" onClick={() => setAsking(true)}>
            Stop
          </button>
        )}
      </div>
      {order.data && <p className="quiet small">{order.data.said}</p>}
      {open && <Output id={command.id} running={running} />}
      {asking && (
        <Dialog
          title={`Stop mlteam ${command.name}?`}
          confirm="Stop it"
          danger
          warning="The step that runs now is lost. Finished steps are kept, and the command can be repeated."
          busy={order.isPending}
          error={order.error}
          done={() =>
            order.mutate(
              { path: `/commands/${command.id}/stop`, body: { confirmed: true } },
              { onSuccess: () => setAsking(false) },
            )
          }
          close={() => setAsking(false)}
        />
      )}
    </li>
  );
}

function Output({ id, running }: { id: string; running: boolean }) {
  const found = useApi<LogText>(`/commands/${id}`, running ? "soon" : false);
  return <Loading of={found}>{(log) => <Log {...log} />}</Loading>;
}

/** Tells what is on the page how many things need the user. */
export function countWaiting(many: number): string {
  return many ? `${count(many, "request")} waiting for you` : "Nothing is waiting for you";
}

export function Drawer(props: { title: string; close: () => void; children: React.ReactNode }) {
  const box = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const shown = box.current;
    if (shown && !shown.open) shown.showModal();
    return () => shown?.close();
  }, []);
  return (
    <dialog ref={box} className="drawer" aria-label={props.title} onCancel={props.close}>
      <header>
        <h2>{props.title}</h2>
        <button type="button" className="quiet-button" aria-label="Close" onClick={props.close}>
          <X className="icon" aria-hidden />
        </button>
      </header>
      <div className="dialog-body">{props.children}</div>
    </dialog>
  );
}
