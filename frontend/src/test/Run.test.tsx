import { screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { address, open } from "./open";
import { RUN, replies } from "./replies";

test("the run says what it is, what it scored and what it cost", async () => {
  open(`/runs/${RUN}`);
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
    `Run ${RUN.slice(0, 8)} Succeeded`,
  );
  expect(screen.getByText("$3.50")).toBeVisible();
  expect(screen.getByText(replies.run.run.run_key)).toBeVisible();
  const tries = within(screen.getByRole("table", { name: "Tries of this run" }));
  expect(tries.getByRole("link", { name: "P1" })).toHaveAttribute("href", `/runs/${RUN}/tries/P1`);
  expect(tries.getByText("Open to retest")).toBeVisible();
});

test("a run that a command drives is running, also when its baseline was scored long ago", async () => {
  const page = { ...replies.run, run: { ...replies.run.run, driven: true, state: "running", status: "succeeded, finishing" } };
  open(`/runs/${RUN}`, { [`/runs/${RUN}`]: page });
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(/Running$/);
  expect(screen.queryByText(/finishing/)).toBeNull();
});

test("the latest events are with the log, closed at first", async () => {
  const page = { ...replies.run, activity: [{ at: "2026-03-04T10:00:00Z", text: "critique: finished after 2 s" }] };
  const { user } = open(`/runs/${RUN}`, { [`/runs/${RUN}`]: page });
  await screen.findByRole("heading", { level: 1 });
  expect(screen.queryByText(/critique: finished/)).toBeNull();
  await user.click(screen.getByRole("tab", { name: "Log" }));
  expect(screen.getByText(/critique: finished after 2 s/)).toBeVisible();
  expect(await screen.findByText(replies.log.text)).toBeVisible();
});

test("each tab is in the address, and shows its part of the run", async () => {
  const { user } = open(`/runs/${RUN}`);
  const expected: [string, string, RegExp][] = [
    ["Error groups", "groups", /./],
    ["Champions", "champions", /baseline/i],
    ["Folds", "folds", /modal/i],
    ["Agent calls", "agents", /lead/i],
    ["Notebook", "notebook", /The lead picked P1/],
    ["Steps", "steps", /critique|critic/i],
    ["Problems", "problems", /container was lost/],
  ];
  for (const [name, id, says] of expected) {
    await user.click(await screen.findByRole("tab", { name: new RegExp(name) }));
    expect(address()).toBe(`/runs/${RUN}?view=${id}`);
    const panel = within(screen.getByRole("tabpanel"));
    expect((await panel.findAllByText(says)).length, name).toBeGreaterThan(0);
  }
});

test("an agent's call opens with what it was asked, and closes", async () => {
  const id = replies.lead.calls[0]?.id;
  const { user } = open(`/runs/${RUN}?step=lead`, { [`/runs/${RUN}/calls/${id}`]: replies.call });
  const panel = within(await screen.findByRole("region", { name: "What the chosen step left" }));
  const call = (await panel.findAllByText(/a-model/))[0]?.closest("summary");
  if (!call) throw new Error("the call cannot be opened");
  await user.click(call);
  await user.click(panel.getByRole("button", { name: "Prompt" }));
  expect(await panel.findByText("Asked of the lead")).toBeVisible();
  await user.click(call);
  expect(panel.queryByText("Asked of the lead")).toBeNull();
});

test("a run that the server does not know says so", async () => {
  open("/runs/0");
  expect(await screen.findByRole("alert")).toHaveTextContent("There is no such thing.");
});
