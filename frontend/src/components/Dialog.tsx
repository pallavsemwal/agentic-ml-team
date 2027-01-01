import { X } from "lucide-react";
import { type FormEvent, type ReactNode, useEffect, useId, useRef, useState } from "react";
import type { ApiError } from "../api";
import { Notice } from "./ui";

/** A question before something is done. What is asked for goes in `children`. */
export function Dialog(props: {
  title: string;
  /** What it costs or cannot undo. */
  warning?: ReactNode;
  confirm: string;
  danger?: boolean;
  busy: boolean;
  error: ApiError | null;
  /** The text that has to be typed in first. */
  typed?: string;
  done: (typed: string) => void;
  close: () => void;
  children?: ReactNode;
}) {
  const box = useRef<HTMLDialogElement>(null);
  const [typed, setTyped] = useState("");
  const id = useId();
  useEffect(() => {
    const shown = box.current;
    if (shown && !shown.open) shown.showModal();
    return () => shown?.close();
  }, []);
  const send = (event: FormEvent) => {
    event.preventDefault();
    props.done(typed);
  };
  return (
    <dialog
      ref={box}
      aria-labelledby={id}
      onCancel={(event) => {
        event.preventDefault();
        props.close();
      }}
    >
      <form onSubmit={send}>
        <header>
          <h2 id={id}>{props.title}</h2>
          <button type="button" className="quiet-button" aria-label="Close" onClick={props.close}>
            <X className="icon" aria-hidden />
          </button>
        </header>
        <div className="dialog-body">
          {props.children}
          {props.warning && <Notice tone={props.danger ? "bad-soft" : "warn"}>{props.warning}</Notice>}
          {props.typed !== undefined && (
            <label className="field">
              <span>
                Type <code>{props.typed}</code> to confirm
              </span>
              <input
                value={typed}
                onChange={(event) => setTyped(event.target.value)}
                autoComplete="off"
                spellCheck={false}
              />
            </label>
          )}
          {props.error && <Notice tone="bad">{props.error.message}</Notice>}
        </div>
        <footer>
          <button type="button" onClick={props.close}>
            Close
          </button>
          <button
            type="submit"
            className={props.danger ? "danger" : "primary"}
            disabled={props.busy || (props.typed !== undefined && typed.trim() !== props.typed)}
          >
            {props.busy ? "Sending..." : props.confirm}
          </button>
        </footer>
      </form>
    </dialog>
  );
}
