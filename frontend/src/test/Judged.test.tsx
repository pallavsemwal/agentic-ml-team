import { screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { open } from "./open";
import { OTHER, RUN, replies } from "./replies";

const card = async (name: string) => within(await screen.findByRole("region", { name }));

test("a try shows its cause and idea status as a guess, apart from the facts", async () => {
  open(`/runs/${RUN}/tries/P1`);
  const why = await card("Why it lost");
  expect(why.getByText("Guess, may be wrong")).toBeVisible();
  expect(why.getByText("Lost for another reason, open to retest")).toBeVisible();
  expect(why.getByText("Likely cause")).toBeVisible();
  expect(why.getByText("The training recipe")).toBeVisible();
  expect(why.getByText("The loss was still falling.")).toBeVisible();
  const facts = await card("The decision");
  expect(facts.queryByText(/guess/i)).toBeNull();
});

test("what a rule set is not called a guess", async () => {
  open(`/runs/${RUN}/tries/P4`);
  const why = await card("Why it lost");
  expect(why.getByText("Set by a rule, not by an agent")).toBeVisible();
  expect(why.queryByText("Guess, may be wrong")).toBeNull();
  expect(why.getByText("None was named")).toBeVisible();
});

test("a prediction says its slice and direction, and whether it held", async () => {
  open(`/runs/${RUN}/tries/P1`);
  const said = await card("What it predicted");
  expect(said.getByText("Did not hold")).toBeVisible();
  expect(said.getByText("Long questions").parentElement).toHaveTextContent(
    "Long questions should go up. It changed by −0.0100.",
  );
});

test("a duplicate links to the earlier idea", async () => {
  open(`/runs/${RUN}/tries/P2`);
  const said = await card("Is it a duplicate?");
  expect(said.getByText("Flagged")).toBeVisible();
  expect(said.getByRole("link", { name: "P1" })).toHaveAttribute("href", `/runs/${OTHER}/tries/P1`);
  expect(said.getByRole("listitem")).toHaveTextContent("91% alike");
  const refused = await card("Refused as a repeat");
  expect(refused.getByRole("link", { name: `run ${OTHER.slice(0, 8)}` })).toHaveAttribute("href", `/runs/${OTHER}`);
  expect(refused.getByText("Longer texts")).toBeVisible();
});

test("what was not recorded is said plainly", async () => {
  open(`/runs/${RUN}/tries/P3`);
  for (const what of ["Cause and status of the idea", "Prediction", "Duplicate check"]) {
    expect(await screen.findByText(`${what}: not recorded`)).toBeVisible();
  }
  expect(await screen.findByText("Diff check: not recorded")).toBeVisible();
});

test("a dataset lists its ideas by status", async () => {
  open("/datasets/recipes");
  const heading = await screen.findByRole("heading", { name: /Lost for another reason, open to retest/ });
  const group = (name: RegExp) =>
    within(screen.getByRole("heading", { name }).closest("section") as HTMLElement);
  expect(heading).toHaveTextContent("2");
  expect(group(/open to retest/).getByText("Harder negatives")).toBeVisible();
  expect(group(/open to retest/).getByText("A slower learning rate")).toBeVisible();
  expect(group(/^Supported/).getByText("A warm start")).toBeVisible();
  expect(group(/^Refuted/).getByText("Longer texts")).toBeVisible();
  expect(group(/^Untested/).getByText("A new pooling")).toBeVisible();
  expect(group(/not recorded/).getByText("Bigger batches")).toBeVisible();
  const words = screen.getByRole("tabpanel").textContent ?? "";
  expect(words.toLowerCase()).not.toContain("confounded");
  expect(screen.getAllByText(/Likely cause, a guess/).length).toBeGreaterThan(0);
});

test("the campaigns of a dataset are on one list", async () => {
  const { user } = open("/datasets/recipes");
  await user.click(await screen.findByRole("tab", { name: "Every idea" }));
  await user.click(screen.getByRole("checkbox", { name: "Only what was tried or refused" }));
  const rows = within(screen.getByRole("table", { name: "Every idea on this dataset" })).getAllByRole("row");
  expect(rows).toHaveLength(replies.history.tries.length + 1);
});
