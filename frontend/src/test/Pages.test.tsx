import { screen, within } from "@testing-library/react";
import { expect, test, vi } from "vitest";
import { takeKey } from "../api";
import { address, open } from "./open";
import { RUN, replies } from "./replies";

test("one can go from the datasets to one try, and back", async () => {
  const { user } = open("/");
  await user.click(await screen.findByRole("link", { name: "recipes" }));
  expect(address()).toBe("/datasets/recipes");
  await user.click(await screen.findByRole("link", { name: "c0c0c0c0" }));
  expect(address()).toBe("/datasets/recipes/c0c0c0c0");
  await user.click(await screen.findByRole("link", { name: new RegExp(RUN.slice(0, 8)) }));
  expect(address()).toBe(`/runs/${RUN}`);
  const tries = within(await screen.findByRole("table", { name: "Tries of this run" }));
  await user.click(tries.getByRole("link", { name: "P1" }));
  expect(address()).toBe(`/runs/${RUN}/tries/P1`);
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent("P1");
  const trail = within(screen.getByRole("navigation", { name: "Where you are" }));
  await user.click(trail.getByRole("link", { name: "recipes" }));
  expect(address()).toBe("/datasets/recipes");
});

test.each([
  ["/", "Datasets"],
  ["/datasets/recipes", "recipes"],
  ["/datasets/recipes/c0c0c0c0", "c0c0c0c0"],
  [`/runs/${RUN}`, `Run ${RUN.slice(0, 8)}`],
  [`/runs/${RUN}/tries/P1`, "P1"],
  [`/runs/${RUN}/tries/baseline`, "Baseline"],
])("%s opens by its address alone", async (path, name) => {
  open(path);
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(name);
  expect(document.title).toContain(name);
});

test("a try has its method, where it ran, its errors and retries, its scores and its cost", async () => {
  open(`/runs/${RUN}/tries/P1`);
  const method = within(await screen.findByRole("region", { name: "The proposed method" }));
  expect(method.getByText("Method 1: change it.")).toBeVisible();
  expect(method.getByText("The score falls on every fold.")).toBeVisible();
  const jobs = within(screen.getByRole("region", { name: "Where it ran, and how long" }));
  expect(jobs.getAllByText(/modal/i).length).toBeGreaterThan(0);
  const errors = within(screen.getByRole("region", { name: "Errors and retries" }));
  expect(errors.getAllByText(/NameError: slow/).length).toBeGreaterThan(0);
  expect(errors.getAllByText(/The container was lost/).length).toBeGreaterThan(0);
  const stat = (name: string) => screen.getByText(name, { selector: "dt" }).parentElement;
  expect(stat("Better by")).toHaveTextContent("−0.0200");
  expect(stat("Retries")).toHaveTextContent(String(replies.tried.totals.retries));
  const recall = replies.tried.scores.find((one) => one.metric === "recall_at_100");
  expect(stat(recall?.label ?? "")).toHaveTextContent(recall?.value.toFixed(4) ?? "no recall");
});

test("an empty database says how to begin", async () => {
  open("/", { "/home": { waiting: [], running: [], latest: null, datasets: [] } });
  expect(await screen.findByText(/No run yet/)).toBeVisible();
});

test("an answer that a page cannot draw is said there, and the app goes on", async () => {
  const hidden = vi.spyOn(console, "error").mockImplementation(() => {});
  const { user } = open("/datasets/recipes/c0c0c0c0", { "/datasets/recipes/versions/c0c0c0c0": {} });
  expect(await screen.findByRole("alert")).toHaveTextContent("This page cannot be drawn");
  hidden.mockRestore();
  await user.click(screen.getByRole("link", { name: "mlteam, all datasets" }));
  expect(await screen.findByRole("link", { name: "recipes" })).toBeVisible();
});

test("an address that is no page says so", async () => {
  open("/nowhere");
  expect(await screen.findByText(/There is no such page/)).toBeVisible();
});

test("the key is taken out of the address and sent with each order", async () => {
  window.history.replaceState(null, "", "/#key=abc-123");
  takeKey();
  expect(window.location.hash).toBe("");
  const asked = vi.fn();
  open("/");
  const real = fetch;
  vi.stubGlobal("fetch", (url: string, init: RequestInit) => {
    asked((init.headers as Record<string, string>)["X-Mlteam-Key"]);
    return real(url, init);
  });
  await screen.findByRole("link", { name: "recipes" });
  expect(localStorage.getItem("mlteam-key")).toBe("abc-123");
  expect(asked.mock.calls.every(([key]) => key === "abc-123")).toBe(true);
});
