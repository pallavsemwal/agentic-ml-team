import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";

// What browsers have and jsdom has not.
HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
  this.open = true;
};
HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
  this.open = false;
};
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
window.scrollTo = () => {};

// Monaco draws on a canvas and needs the sizes of a real browser. Its place is taken by a list of
// what the page hands to it, so the tests can check that.
vi.mock("../components/CodeDiff", async () => await import("./CodeStandIn"));

beforeEach(() => {
  localStorage.clear();
  document.title = "";
});
afterEach(cleanup);
