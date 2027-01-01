import { screen, waitFor, within } from "@testing-library/react";
import { expect, test } from "vitest";
import type { Pending, RunPage } from "../types";
import { open, refusal } from "./open";
import { RUN, replies } from "./replies";

const KEY = replies.run.run.run_key;
const started = { id: "c1", name: "improve", args: [], run_id: RUN, started: "2026-03-04T10:00:00Z", state: "running", exit_code: null, ended: null };
const dialog = (name: string) => within(screen.getByRole("dialog", { name }));
const withRun = (change: Partial<RunPage["run"]>) => ({
  [`/runs/${RUN}`]: { ...replies.run, run: { ...replies.run.run, ...change } },
});

test("a campaign starts only after its cost is said and confirmed", async () => {
  const { user, orders } = open(`/runs/${RUN}`, { "/commands/improve": started });
  await user.click(await screen.findByRole("button", { name: "Continue the campaign" }));
  const asks = dialog("Continue the campaign?");
  expect(asks.getByText(/asks paid models and uses the GPU/)).toHaveTextContent(
    "Your caps are $30.00 for a run and $60.00 for a month. $3.50 of this run's $20.00 is spent.",
  );
  expect(orders).toEqual([]);
  await user.click(asks.getByRole("button", { name: "Continue the campaign" }));
  expect(await screen.findByText(/^Started\./)).toBeVisible();
  expect(orders).toEqual([
    {
      path: "/commands/improve",
      body: { run_id: RUN, data: "data/recipes", reviewed: false, descriptions: null, confirmed: true },
      key: "",
    },
  ]);
});

test("closing the question sends nothing", async () => {
  const { user, orders } = open(`/runs/${RUN}`);
  await user.click(await screen.findByRole("button", { name: "Continue the campaign" }));
  await user.click(dialog("Continue the campaign?").getAllByRole("button", { name: "Close" })[0] as HTMLElement);
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(orders).toEqual([]);
});

test("the final test needs the run's name typed in", async () => {
  const { user, orders } = open(`/runs/${RUN}`, { "/commands/final-test": started });
  await user.click(await screen.findByRole("button", { name: "Final test" }));
  const asks = dialog("Score the champion on the sealed test set?");
  const confirm = asks.getByRole("button", { name: "Open the test set" });
  const typed = asks.getByLabelText(/to confirm/);
  expect(confirm).toBeDisabled();
  await user.type(typed, KEY.slice(0, -1));
  expect(confirm).toBeDisabled();
  await user.type(typed, KEY.slice(-1));
  expect(confirm).toBeEnabled();
  await user.click(confirm);
  await waitFor(() => expect(orders).toHaveLength(1));
  expect(orders[0]).toMatchObject({ path: "/commands/final-test", body: { run_id: RUN, name: KEY } });
});

test("a failed run can be retried, with the data and seed that it had", async () => {
  const { user, orders } = open(`/runs/${RUN}`, { ...withRun({ status: "failed", state: "failed" }), "/commands/run": started });
  await user.click(await screen.findByRole("button", { name: "Retry" }));
  expect(screen.queryByRole("button", { name: /campaign/ })).toBeNull();
  const asks = dialog("Retry this run?");
  expect(asks.getByText(/asks paid models again/)).toBeVisible();
  await user.click(asks.getByRole("button", { name: "Retry" }));
  await waitFor(() => expect(orders).toHaveLength(1));
  expect(orders[0]?.body).toMatchObject({ run_id: RUN, retry: true, seed: 42, confirmed: true });
});

test("a run that a command drives can be cancelled, and not started twice", async () => {
  const { user, orders } = open(`/runs/${RUN}`, { ...withRun({ driven: true }), "/commands/cancel": started });
  const start = await screen.findByRole("button", { name: "Continue the campaign" });
  expect(start).toBeDisabled();
  expect(screen.getByRole("button", { name: "Final test" })).toBeDisabled();
  await user.click(screen.getByRole("button", { name: "Cancel" }));
  const asks = dialog("Cancel what runs now?");
  expect(asks.getByText(/its work is lost/)).toBeVisible();
  await user.click(asks.getByRole("button", { name: "Cancel the run" }));
  await waitFor(() => expect(orders[0]?.path).toBe("/commands/cancel"));
});

test("what the server refuses is said, and the question stays open", async () => {
  const no = refusal("Not done: a command is running this run.", 409);
  const { user } = open(`/runs/${RUN}`, { "/commands/improve": no });
  await user.click(await screen.findByRole("button", { name: "Continue the campaign" }));
  const asks = dialog("Continue the campaign?");
  await user.click(asks.getByRole("button", { name: "Continue the campaign" }));
  expect(await asks.findByRole("alert")).toHaveTextContent("Not done: a command is running this run.");
  expect(screen.queryByText(/^Started\./)).toBeNull();
});

test("publishing is off without MLflow, and says why", async () => {
  open(`/runs/${RUN}`);
  const publish = await screen.findByRole("button", { name: "Publish" });
  await waitFor(() => expect(publish).toBeDisabled());
  expect(publish).toHaveAttribute("title", expect.stringContaining("MLTEAM_MLFLOW_URL"));
});

const request: Pending = {
  id: 7, run_id: RUN, run_key: KEY, gate: "spend", subject: "P1", what: "spend more on P1",
  why: "It is the clearest test.", asked: "2026-03-04T10:00:00Z", expires: null, answer: "none yet",
  opens_test_set: false, how: "mlteam approve", cost_usd: 1.5, champion: 1, hypothesis: "A slower learning rate",
};
const waiting = (more: Partial<Pending> = {}) => ({
  "/home": { ...replies.home, waiting: [{ ...request, ...more }] },
  [`/runs/${RUN}/requests/7`]: { said: "Approved: P1" },
});

test("a request is approved or rejected after a question", async () => {
  const { user, orders } = open("/", waiting());
  const card = within(await screen.findByRole("article", { name: /spend more on P1/ }));
  expect(card.getByText(/It would cost at most \$1\.50/)).toBeVisible();
  await user.click(card.getByRole("button", { name: "Reject" }));
  expect(orders).toEqual([]);
  await user.click(dialog("Reject this request?").getByRole("button", { name: "Reject" }));
  await waitFor(() => expect(orders).toHaveLength(1));
  expect(orders[0]).toMatchObject({
    path: `/runs/${RUN}/requests/7`, body: { verdict: "rejected", confirmed: true },
  });
});

test("approving that the test set opens needs the run's name too", async () => {
  const { user, orders } = open("/", waiting({ opens_test_set: true }));
  await user.click(await screen.findByRole("button", { name: "Approve" }));
  const asks = dialog("Approve this request?");
  const confirm = asks.getByRole("button", { name: "Approve" });
  expect(asks.getByText(/opens only once/)).toBeVisible();
  expect(screen.getByText("It scores champion 1: A slower learning rate")).toBeVisible();
  expect(confirm).toBeDisabled();
  await user.type(asks.getByLabelText(/to confirm/), KEY);
  await user.click(confirm);
  await waitFor(() => expect(orders).toHaveLength(1));
  expect(orders[0]?.body).toEqual({ verdict: "approved", confirmed: true, name: KEY });
});

test("what was started is listed with its output, and can be stopped", async () => {
  const { user, orders } = open("/", {
    "/commands": { commands: [started] },
    "/commands/c1": { text: "round 1 begins", cut: false },
    "/commands/c1/stop": { said: "Asked it to stop." },
  });
  await user.click(await screen.findByRole("button", { name: /Commands/ }));
  expect(await screen.findByText("round 1 begins")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Stop" }));
  expect(orders).toEqual([]);
  await user.click(dialog("Stop mlteam improve?").getByRole("button", { name: "Stop it" }));
  expect(await screen.findByText("Asked it to stop.")).toBeVisible();
  expect(orders[0]).toMatchObject({ path: "/commands/c1/stop", body: { confirmed: true } });
});
