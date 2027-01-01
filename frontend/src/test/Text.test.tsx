import { screen } from "@testing-library/react";
import { expect, test } from "vitest";
import type { TryPage } from "../types";
import { open } from "./open";
import { RUN, replies } from "./replies";

const LOUD = '![x](http://example.com/x.png) <img src="http://example.com/y.png"> [a](http://b.c) $\\frac{1}{2}$';

/** The same reply, with every text of an agent replaced. */
function loud(page: TryPage): TryPage {
  const changed = structuredClone(page);
  if (!changed.proposal?.assessment) throw new Error("no proposal");
  changed.proposal.hypothesis = LOUD;
  changed.proposal.reason = LOUD;
  changed.proposal.disproof = LOUD;
  changed.proposal.assessment.summary = LOUD;
  changed.proposal.assessment.evidence = [LOUD];
  changed.notebook.forEach((entry) => Object.assign(entry, { summary: LOUD }));
  changed.errors = [{ what: LOUD, detail: LOUD }];
  return changed;
}

test("what agents and jobs wrote is never drawn as HTML or Markdown", async () => {
  const path = `/runs/${RUN}/tries/P1`;
  const { container } = open(path, { [path]: loud(replies.tried) });
  expect((await screen.findAllByText(LOUD)).length).toBeGreaterThan(5);
  expect(container.querySelector("img")).toBeNull();
  expect(container.querySelectorAll('a[href^="http"]')).toHaveLength(0);
});

test("the brief of a run is text too", async () => {
  const page = { ...replies.run, run: { ...replies.run.run, brief: LOUD } };
  const { container, user } = open(`/runs/${RUN}`, { [`/runs/${RUN}`]: page });
  await user.click(await screen.findByText("The brief"));
  expect(await screen.findByText(LOUD)).toBeVisible();
  expect(container.querySelector("img")).toBeNull();
});
