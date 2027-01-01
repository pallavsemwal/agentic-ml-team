import { useState } from "react";
import { Link } from "react-router";
import { useOrder } from "../api";
import { capital, day, usd } from "../format";
import type { Pending, Request } from "../types";
import { Dialog } from "./Dialog";
import { Notice, Said, paths } from "./ui";

/** A request that waits for the user, with the two answers to it. */
export function Waiting({ request, named }: { request: Request | Pending; named?: boolean }) {
  const [asking, setAsking] = useState<"approved" | "rejected" | null>(null);
  const [said, setSaid] = useState<string | null>(null);
  const order = useOrder<{ said: string }>();
  const more = "cost_usd" in request ? request : null;
  const opens = request.opens_test_set && asking === "approved";
  const send = (name: string) =>
    order.mutate(
      {
        path: `/runs/${request.run_id}/requests/${request.id}`,
        body: { verdict: asking, confirmed: true, name },
      },
      {
        onSuccess: (reply) => {
          setSaid(reply.said);
          setAsking(null);
        },
      },
    );
  return (
    <article className="waiting" aria-label={`Waiting for you: ${request.what}`}>
      <div className="waiting-text">
        <p className="waiting-what">{capital(request.what)}</p>
        {request.why && <Said>{request.why}</Said>}
        {more && request.opens_test_set ? (
          <Said>
            {more.champion === null
              ? "The run has no champion on record."
              : `It scores champion ${more.champion}: ${more.hypothesis}`}
          </Said>
        ) : (
          more?.hypothesis && <Said>{`Idea: ${more.hypothesis}`}</Said>
        )}
        <p className="quiet small">
          {named && (
            <>
              Run <Link to={paths.run(request.run_id)}>{request.run_key}</Link>.{" "}
            </>
          )}
          Asked {day(request.asked)}
          {request.expires && `, expires ${day(request.expires)}`}
          {more?.cost_usd != null && `. It would cost at most ${usd(more.cost_usd)}`}
          {!request.opens_test_set && more?.champion != null && `. Best model so far: champion ${more.champion}`}.
        </p>
        {said && <Notice tone="good">{said}</Notice>}
      </div>
      {!said && (
        <div className="buttons">
          <button type="button" onClick={() => setAsking("rejected")}>
            Reject
          </button>
          <button type="button" className="primary" onClick={() => setAsking("approved")}>
            Approve
          </button>
        </div>
      )}
      {asking && (
        <Dialog
          title={`${asking === "approved" ? "Approve" : "Reject"} this request?`}
          confirm={asking === "approved" ? "Approve" : "Reject"}
          danger={opens}
          warning={
            opens
              ? "The sealed test set opens only once for this data. That cannot be undone."
              : "Your answer is recorded with your name and cannot be changed."
          }
          typed={opens ? request.run_key : undefined}
          busy={order.isPending}
          error={order.error}
          done={send}
          close={() => {
            order.reset();
            setAsking(null);
          }}
        >
          <p>{capital(request.what)}</p>
        </Dialog>
      )}
    </article>
  );
}
