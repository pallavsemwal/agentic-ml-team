import {
  type Edge, Handle, MarkerType, type Node, type NodeProps, Position, ReactFlow,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { capital, time, usd } from "../format";
import type { Graph, GraphNode } from "../types";
import { StateIcon, look } from "./ui";

const WIDE = 216;
const TALL = 104;
const ACROSS = 52;
const DOWN = 56;

type Step = Node<{ step: GraphNode }, "step">;
const Chosen = createContext<{ name: string | null; choose: (name: string) => void }>({
  name: null,
  choose: () => {},
});

function StepNode({ data }: NodeProps<Step>) {
  const { step } = data;
  const { name, choose } = useContext(Chosen);
  const sides = [Position.Left, Position.Right, Position.Top, Position.Bottom];
  return (
    <>
      {sides.flatMap((side) => [
        <Handle key={`in-${side}`} id={`in-${side}`} type="target" position={side} isConnectable={false} />,
        <Handle key={`out-${side}`} id={`out-${side}`} type="source" position={side} isConnectable={false} />,
      ])}
      <button
        type="button"
        className={`step nodrag nopan tone-${look(step.status).tone} status-${step.status.replaceAll(" ", "-")}`}
        style={{ pointerEvents: "all" }} // React Flow takes them from nodes that cannot be moved.
        aria-pressed={name === step.id}
        aria-label={`${step.who}: ${step.title}. ${step.status}${step.note ? `, ${step.note}` : ""}`}
        onClick={() => choose(step.id)}
      >
        <span className="step-top">
          <StateIcon state={step.status} />
          <strong>{step.who}</strong>
          {step.times > 1 && <span className="times">{step.times}×</span>}
        </span>
        <span className="step-title">{step.title}</span>
        <span className="step-note">{step.note ? capital(step.note) : capital(step.status)}</span>
        {(step.seconds !== null || step.cost_usd !== null) && (
          <span className="step-foot">
            {step.seconds !== null && <span>{time(step.seconds)}</span>}
            {step.cost_usd !== null && <span>{usd(step.cost_usd)}</span>}
          </span>
        )}
      </button>
    </>
  );
}

const KINDS = { step: StepNode };

/** The steps in rows that turn at each end, so that the last one is next to the first again. */
export function arrange(graph: Graph, across: number, loops: boolean): { nodes: Step[]; edges: Edge[] } {
  const place = (at: number) => {
    const row = Math.floor(at / across);
    const along = at % across;
    return { row, column: row % 2 ? across - 1 - along : along };
  };
  const nodes = graph.nodes.map((step, at): Step => {
    const { row, column } = place(at);
    return {
      id: step.id,
      type: "step",
      position: { x: column * (WIDE + ACROSS), y: row * (TALL + DOWN) },
      width: WIDE,
      height: TALL,
      data: { step },
      draggable: false,
      selectable: false,
      focusable: false,
    };
  });
  const order = new Map(graph.nodes.map((step, at) => [step.id, at]));
  const edges = graph.edges.map(({ source, target }): Edge => {
    const from = place(order.get(source) ?? 0);
    const to = place(order.get(target) ?? 0);
    const [out, into] =
      from.row !== to.row ? ["bottom", "top"] : from.column < to.column ? ["right", "left"] : ["left", "right"];
    const reached = graph.nodes[order.get(target) ?? 0]?.status ?? "";
    return {
      id: `${source}-${target}`,
      source,
      target,
      sourceHandle: `out-${out}`,
      targetHandle: `in-${into}`,
      animated: reached === "running",
      className: reached === "pending" || reached === "not reached" ? "ahead" : undefined,
      markerEnd: { type: MarkerType.ArrowClosed },
      focusable: false,
    };
  });
  const [first, last] = [graph.nodes[0], graph.nodes.at(-1)];
  if (loops && first && last && first !== last) {
    const near = place(graph.nodes.length - 1).row === 1;
    edges.push({
      id: "again",
      source: last.id,
      target: first.id,
      sourceHandle: near ? "out-top" : "out-left",
      targetHandle: near ? "in-bottom" : "in-left",
      type: "smoothstep",
      label: "next round",
      className: "again",
      markerEnd: { type: MarkerType.ArrowClosed },
      focusable: false,
    });
  }
  return { nodes, edges };
}

/** The agents of one round and what each did. A click on one shows what it left. */
export function AgentGraph(props: {
  graph: Graph;
  loops: boolean;
  chosen: string | null;
  choose: (name: string) => void;
  label: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(1100);
  useEffect(() => {
    if (!box.current || typeof ResizeObserver === "undefined") return;
    const watched = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    watched.observe(box.current);
    return () => watched.disconnect();
  }, []);
  const many = props.graph.nodes.length;
  const across = width < 700 ? 2 : Math.min(many, many === 5 && width > 1000 ? 5 : 4);
  const { nodes, edges } = useMemo(
    () => arrange(props.graph, across, props.loops),
    [props.graph, across, props.loops],
  );
  const rows = Math.ceil(many / across);
  const loop = props.loops && rows > 2 ? 60 : 0; // The way back is drawn beside the steps.
  const full = across * (WIDE + ACROSS) - ACROSS + loop;
  const zoom = Math.min(1.1, (width - 24) / full);
  const chosen = useMemo(
    () => ({ name: props.chosen, choose: props.choose }),
    [props.chosen, props.choose],
  );
  return (
    <div
      ref={box}
      className="graph"
      style={{ height: (rows * (TALL + DOWN) - DOWN) * zoom + 40 }}
      role="group"
      aria-label={props.label}
    >
      <Chosen value={chosen}>
        <ReactFlow
          key={across} // Another arrangement is fitted to the window again.
          nodes={nodes}
          edges={edges}
          nodeTypes={KINDS}
          viewport={{
            x: (width - full * zoom) / 2 + loop * zoom,
            y: 20,
            zoom,
          }}
          nodesConnectable={false}
          panOnDrag={false}
          panOnScroll={false}
          zoomOnScroll={false}
          zoomOnPinch={false}
          zoomOnDoubleClick={false}
          preventScrolling={false}
        />
      </Chosen>
    </div>
  );
}
