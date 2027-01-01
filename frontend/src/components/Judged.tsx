import { Link } from "react-router";
import { capital, day, gain } from "../format";
import type { Assessment, Duplicates, Prediction } from "../types";
import { Badge, Card, NotRecorded, Said, paths } from "./ui";

/** The one place that says how sure a reading is, so that no guess passes for a fact. */
function Kind({ of }: { of: Assessment }) {
  if (!of.recorded) return <span className="rule-tag">Worked out now, not recorded</span>;
  return of.guess ? (
    <span className="guess-tag">Guess, may be wrong</span>
  ) : (
    <span className="rule-tag">Set by a rule, not by an agent</span>
  );
}

export function StatusBadge({ of }: { of: Assessment | null }) {
  if (!of?.status) return <NotRecorded />;
  return <Badge state={of.status} text={short(of.status)} />;
}

/** "Confounded" alone reads like a failure, so it is never shown alone. */
export function short(status: string): string {
  return status === "confounded" ? "open to retest" : status;
}

/** Without a cause, only an idea that held up did not lose. */
export function cause(of: Assessment): string {
  return of.cause_said ?? (of.status === "supported" ? "none, it did not lose" : "none was named");
}

export function AssessmentCard({ of, lost, run }: { of: Assessment | null; lost: boolean; run: string }) {
  return (
    <Card
      title={lost ? "Why it lost" : "What it says of the idea"}
      className="judged"
      side={of && <Kind of={of} />}
    >
      {of === null ? (
        <p>
          <NotRecorded what="Cause and status of the idea" />
        </p>
      ) : (
        <>
          <dl className="facts">
            <div>
              <dt>Idea</dt>
              <dd>
                {of.status ? (
                  <>
                    <Badge state={of.status} /> {capital(of.status_said ?? "")}
                  </>
                ) : (
                  <NotRecorded />
                )}
              </dd>
            </div>
            <div>
              <dt>{of.guess ? "Likely cause" : "Cause"}</dt>
              <dd>{capital(cause(of))}</dd>
            </div>
          </dl>
          <Said>{of.summary}</Said>
          {of.evidence.length > 0 && (
            <>
              <h3>What that rests on</h3>
              <ul className="plain-list">
                {of.evidence.map((one) => (
                  <li key={one}>{one}</li>
                ))}
              </ul>
            </>
          )}
          <p className="quiet small">
            {of.at
              ? `Written ${day(of.at)}${of.written_by_run && of.written_by_run !== run ? `, by the later run ${of.written_by_run.slice(0, 8)}` : ""}`
              : "The notebook has no entry that says this. It follows from the other records."}
          </p>
        </>
      )}
    </Card>
  );
}

export function heldState(of: Prediction): string {
  return of.held === null ? "not known yet" : of.held ? "held" : "did not hold";
}

export function PredictionCard({ of }: { of: Prediction | null }) {
  return (
    <Card title="What it predicted" side={of && <Badge state={heldState(of)} />}>
      {of === null ? (
        <p>
          <NotRecorded what="Prediction" />
        </p>
      ) : (
        <>
          <p>
            <strong>{capital(of.slice)}</strong> should go <strong>{of.direction}</strong>.{" "}
            {of.change === null ? "It is not measured yet." : `It changed by ${gain(of.change)}.`}
          </p>
          {of.cites.length > 0 && (
            <>
              <h3>Based on</h3>
              <ul className="plain-list">
                {of.cites.map((one) => (
                  <li key={one}>{one}</li>
                ))}
              </ul>
            </>
          )}
        </>
      )}
    </Card>
  );
}

export function DuplicatesCard({ of }: { of: Duplicates | null }) {
  return (
    <Card
      title="Is it a duplicate?"
      side={of && <Badge state={of.flagged ? "concern" : "clear"} text={of.flagged ? "flagged" : "no"} />}
    >
      {of === null ? (
        <p>
          <NotRecorded what="Duplicate check" />
        </p>
      ) : of.matches.length === 0 ? (
        <p>{of.flagged ? "It was flagged, without naming an idea." : "No earlier idea is close to it."}</p>
      ) : (
        <ul className="plain-list">
          {of.matches.map((one) => (
            <li key={`${one.run_id}${one.proposal}`}>
              <Link className="strong" to={paths.try(one.run_id, one.proposal)}>
                {one.proposal}
              </Link>{" "}
              of run {one.run_id.slice(0, 8)}
              {one.similarity !== null && `, ${Math.round(100 * one.similarity)}% alike`}
              {one.status_said && `: ${one.status_said}`}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
