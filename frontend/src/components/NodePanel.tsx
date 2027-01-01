import { X } from "lucide-react";
import { useApi } from "../api";
import { capital, time, usd } from "../format";
import type { NodeDetail } from "../types";
import { Builds, Calls, Decision, Entries, Picks, ReviewOf } from "./Details";
import { Waiting } from "./Requests";
import { Badge, Empty, Loading, Said, Table, TryLink } from "./ui";

/** All that one step of the graph left. */
export function NodePanel(props: {
  run: string;
  round: number;
  name: string;
  live: boolean;
  close: () => void;
}) {
  const { run, round, name } = props;
  const found = useApi<NodeDetail>(`/runs/${run}/rounds/${round}/nodes/${name}`, props.live ? "soon" : "later");
  return (
    <section className="panel" aria-label="What the chosen step left" aria-live="off">
      <Loading of={found}>
        {(node) => (
          <>
            <header>
              <div>
                <h3>
                  {node.who} <Badge state={node.status} />
                </h3>
                <p className="quiet">
                  {node.title}
                  {node.seconds !== null && `, ${time(node.seconds)}`}
                  {node.cost_usd !== null && `, ${usd(node.cost_usd)}`}
                  {node.times > 1 && `, ${node.times} times`}
                  {node.note && `. ${capital(node.note)}`}
                </p>
              </div>
              <button type="button" className="quiet-button" aria-label="Close this step" onClick={props.close}>
                <X className="icon" aria-hidden />
              </button>
            </header>
            {node.errors.map((error) => (
              <div key={error} className="notice tone-bad">
                <Said mono>{error}</Said>
              </div>
            ))}
            <Left run={run} node={node} />
          </>
        )}
      </Loading>
    </section>
  );
}

function Left({ run, node }: { run: string; node: NodeDetail }) {
  const nothing =
    !node.entries.length && !node.calls.length && !node.errors.length && !node.builds?.length &&
    !node.decision && !node.review && !node.picks?.length && !node.policy?.length &&
    !node.requests?.length && !node.proposals?.length;
  if (nothing) return <Empty>This step left nothing{node.status === "done" ? "" : " yet"}.</Empty>;
  return (
    <>
      {node.requests?.map((request) =>
        request.answer === "none yet" ? (
          <Waiting key={request.id} request={request} />
        ) : (
          <p key={request.id}>
            {capital(request.what)}: <Badge state={request.answer} />
          </p>
        ),
      )}
      {node.decision && <Decision of={node.decision} />}
      {node.picks && node.picks.length > 0 && <Picks run={run} picks={node.picks} />}
      {node.proposals && node.proposals.length > 0 && (
        <ul className="plain-list">
          {node.proposals.map((one) => (
            <li key={one.name}>
              <p>
                <TryLink run={run} name={one.name} /> <Badge state={one.state} />{" "}
                <span className="quiet small">
                  {one.type.replaceAll("_", " ")}, at most {usd(one.max_cost_usd)}
                </span>
              </p>
              <Said>{one.hypothesis}</Said>
              {Object.entries(one.change).map(([name, value]) => (
                <Said key={name}>{`${capital(name)}: ${value}`}</Said>
              ))}
              {one.reason && <Said>{`Why: ${one.reason}`}</Said>}
            </li>
          ))}
        </ul>
      )}
      {node.policy && node.policy.length > 0 && (
        <Table
          caption="What the policy said"
          columns={[
            { name: "Idea", cell: (one) => <TryLink run={run} name={one.proposal} /> },
            { name: "Policy", cell: (one) => <Badge state={one.ruling} /> },
            { name: "Why", cell: (one) => one.why || "–", wide: true },
          ]}
          rows={node.policy}
          id={(one) => one.proposal}
        />
      )}
      {node.builds && <Builds builds={node.builds} />}
      {node.review && <ReviewOf review={node.review} />}
      {node.calls.length > 0 && (
        <>
          <h4>What the agent was asked</h4>
          <Calls run={run} calls={node.calls} />
        </>
      )}
      {node.entries.length > 0 && (
        <>
          <h4>In the notebook</h4>
          <Entries entries={node.entries} />
        </>
      )}
    </>
  );
}
