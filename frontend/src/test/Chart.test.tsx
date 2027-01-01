import { expect, test } from "vitest";
import { apart, scale } from "../components/Chart";

test("names that are close together are at different heights", () => {
  expect(apart([10, 300])).toEqual([0, 0]);
  expect(apart([300, 290, 10])).toEqual([1, 0, 0]);
  expect(apart([])).toEqual([]);
});

test("a scale has round values that cover the numbers", () => {
  const { ticks, at, text } = scale([-0.0126, 0.0026], 100);
  expect(ticks.map(text)).toEqual(["-0.015", "-0.010", "-0.005", "0.000", "0.005"]);
  expect([at(-0.015), at(0.005)].map(Math.round)).toEqual([0, 100]);
});
