import { act, render, screen, waitFor, within } from "@testing-library/react";
import { expect, test, vi } from "vitest";
import { AgentGraph, arrange } from "../components/AgentGraph";
import type { Graph, RunPage } from "../types";
import { address, open } from "./open";
import { RUN, replies } from "./replies";

const step = (id: string, status: string, note = "") => ({
  id, title: `What ${id} does`, who: id, status, note, seconds: null, cost_usd: null, times: 1,
});
const graph: Graph = {
  nodes: [step("one", "done"), step("two", "running", "<img src=x> **bold**"), step("three", "pending")],
  edges: [{ source: "one", target: "two" }, { source: "two", target: "three" }],
};

test("running, finished and waiting steps look different, and a note is drawn as it is", () => {
  const { container } = render(
    <AgentGraph graph={graph} loops={false} chosen={null} choose={() => {}} label="Steps" />,
  );
  const of = (name: string) => within(container).getByRole("button", { name: new RegExp(`^${name}:`), hidden: true });
  const looks = ["one", "two", "three"].map((name) => of(name).className);
  expect(new Set(looks).size).toBe(3);
  expect(of("two")).toHaveClass("tone-run");
  expect(of("two").querySelector(".spins")).not.toBeNull();
  expect(of("one").querySelector(".spins")).toBeNull();
  expect(of("two")).toHaveTextContent("<img src=x> **bold**");
  expect(container.querySelector("img, strong b")).toBeNull();
});

test("no two steps overlap, in any width", () => {
  const many = { nodes: Array.from({ length: 9 }, (_, n) => step(`s${n}`, "done")), edges: [] };
  for (const across of [2, 4, 5]) {
    const places = arrange(many, across, true).nodes.map((node) => node.position);
    for (const [at, a] of places.entries()) {
      for (const b of places.slice(at + 1)) {
        expect(Math.abs(a.x - b.x) >= 216 || Math.abs(a.y - b.y) >= 104).toBe(true);
      }
    }
  }
});

const inGraph = async (name: RegExp) => {
  const shown = await screen.findByRole("group", { name: "The agents of round 1" });
  return within(shown).getByRole("button", { name, hidden: true });
};

test("a click on a step opens what it left, and the address keeps it", async () => {
  const { user } = open(`/runs/${RUN}`);
  await user.click(await inGraph(/^Lead/i));
  const panel = within(await screen.findByRole("region", { name: "What the chosen step left" }));
  expect((await panel.findAllByText(/It is the clearest test/)).length).toBeGreaterThan(0);
  expect(address()).toBe(`/runs/${RUN}?step=lead`);
  await user.click(panel.getByRole("button", { name: "Close this step" }));
  expect(screen.queryByRole("region", { name: "What the chosen step left" })).toBeNull();
  expect(address()).toBe(`/runs/${RUN}`);
});

test("the address of a step opens it again", async () => {
  const { user } = open(`/runs/${RUN}?round=1&step=build`);
  const panel = within(await screen.findByRole("region", { name: "What the chosen step left" }));
  expect(await panel.findByText("Did not work")).toBeVisible();
  await user.click(panel.getByText("Try 1"));
  expect(await panel.findByText("NameError: slow")).toBeVisible();
});

test("the graph of a run that goes on is asked for again by itself", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const going: RunPage = structuredClone(replies.run);
    going.run.driven = true;
    const lead = () => going.rounds[0]?.graph.nodes.find((node) => node.id === "lead");
    Object.assign(lead() ?? {}, { status: "running" });
    const { says } = open(`/runs/${RUN}`, { [`/runs/${RUN}`]: going });
    expect(await inGraph(/^Lead.*running/i)).toBeInTheDocument();
    says[`/runs/${RUN}`] = replies.run;
    await act(() => vi.advanceTimersByTimeAsync(3_100));
    await waitFor(async () => expect(await inGraph(/^Lead.*done/i)).toBeInTheDocument());
  } finally {
    vi.useRealTimers();
  }
});
