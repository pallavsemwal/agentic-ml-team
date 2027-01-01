import { screen, within } from "@testing-library/react";
import { expect, test } from "vitest";
import { open } from "./open";
import { RUN, replies } from "./replies";

test("the code is shown as a change, or as the final code", async () => {
  const { user } = open(`/runs/${RUN}/tries/P1`);
  await user.click(await screen.findByRole("button", { name: /train\.py/ }));
  expect(await screen.findByTestId("before")).toHaveTextContent("return 1e-5");
  expect(screen.getByTestId("after")).toHaveTextContent("return 3e-6");
  await user.click(screen.getByRole("button", { name: "Final code" }));
  expect(screen.getByRole("figure", { name: "train.py, the final code" })).toBeVisible();
  expect(screen.queryByTestId("before")).toBeNull();
});

test("the head of the code says how many places are outside the idea, and each file how many", async () => {
  open(`/runs/${RUN}/tries/P1`);
  const code = within(await screen.findByRole("region", { name: "The code, and what changed" }));
  expect(await code.findByText("2 places outside the idea")).toBeVisible();
  expect(code.getByRole("button", { name: /train\.py/ })).toHaveTextContent("1");
  expect(code.getByRole("button", { name: /encode\.py/ })).toHaveTextContent("1");
});

test("the code that changed is opened first, and settings are laid out to be compared", async () => {
  const file = (name: string, before: string, after: string) => ({ name, before, after, changed: true, flags: [] });
  const settings = file("settings.json", '{"epochs": 1}', '{"epochs": 1}\n');
  const { user } = open(`/runs/${RUN}/tries/P1`, {
    [`/runs/${RUN}/tries/P1/code`]: {
      ...replies.code,
      files: [settings, file("encode.py", "a = 1", "a = 2"), file("more.json", '{"b": 1}', '{"b": 2}')],
    },
  });
  expect(await screen.findByRole("figure", { name: "encode.py, what changed" })).toBeVisible();
  expect(screen.getByRole("button", { name: "settings.json same" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "more.json" }));
  expect(screen.getByTestId("after").textContent).toBe('{\n  "b": 2\n}');
});

test("a diff check that failed is not a check that found nothing", async () => {
  open(`/runs/${RUN}/tries/P4`, {
    [`/runs/${RUN}/tries/P4/code`]: {
      ...replies.code,
      check: { recorded: true, checked: false, problem: "No reply.", flagged: 0 },
    },
  });
  expect(await screen.findByText("The diff check itself failed")).toBeVisible();
  expect(screen.getByText("The diff check could not finish: No reply.")).toBeVisible();
  expect(screen.queryByText(/nothing outside the idea/)).toBeNull();
});
