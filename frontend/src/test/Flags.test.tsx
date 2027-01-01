// The code view itself, with a stand-in for Monaco that keeps what it is told to draw.
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { replies } from "./replies";

const drawn = vi.hoisted(() => ({
  marks: [] as { range: number[]; options: Record<string, unknown> }[],
  notes: [] as { afterLineNumber: number; domNode: HTMLElement }[],
  shown: [] as number[],
  models: [] as string[],
}));

vi.unmock("../components/CodeDiff");
vi.mock("monaco-editor/features/codicon/register", () => ({}));
vi.mock("monaco-editor/features/diffEditor/register", () => ({}));
vi.mock("monaco-editor/features/find/register", () => ({}));
vi.mock("monaco-editor/languages/definitions/python/register", () => ({}));
vi.mock("monaco-editor/editor/editor.worker?worker", () => ({ default: class {} }));
vi.mock("monaco-editor/editor/editor.api", () => {
  const editor = {
    createDecorationsCollection: (marks: typeof drawn.marks) => drawn.marks.push(...marks),
    changeViewZones: (change: (zones: unknown) => void) =>
      change({ addZone: (zone: (typeof drawn.notes)[number]) => drawn.notes.push(zone) }),
    getContentHeight: () => 200,
    onDidContentSizeChange: () => ({ dispose() {} }),
    revealLineInCenter: (line: number) => drawn.shown.push(line),
    setPosition() {},
    focus() {},
    dispose() {},
  };
  return {
    Range: class {
      constructor(...at: number[]) {
        return at;
      }
    },
    languages: { register() {}, setMonarchTokensProvider() {} },
    editor: {
      create: () => editor,
      createDiffEditor: () => ({ setModel() {}, getModifiedEditor: () => editor, dispose() {} }),
      createModel: (text: string) => {
        drawn.models.push(text);
        return { dispose() {} };
      },
      defineTheme() {},
      setTheme() {},
    },
  };
});

test("flagged lines are coloured, with the reason at the line and in a list", async () => {
  const { default: CodeDiff } = await vi.importActual<typeof import("../components/CodeDiff")>(
    "../components/CodeDiff",
  );
  const file = replies.code.files.find((one) => one.name === "train.py");
  if (!file) throw new Error("no train.py");
  render(<CodeDiff file={file} whole={false} />);
  expect(drawn.models).toEqual([file.after, file.before]);
  expect(drawn.marks.map((mark) => mark.range)).toEqual([[6, 1, 6, 1]]);
  expect(drawn.marks[0]?.options.className).toBe("flag-line");
  const reason = "The idea changes the learning rate, and not the epochs. <b>x</b>";
  expect(drawn.notes[0]?.afterLineNumber).toBe(6);
  expect(drawn.notes[0]?.domNode).toHaveTextContent(`Flagged: ${reason}`);
  expect(drawn.notes[0]?.domNode.querySelector("b")).toBeNull();
  expect(screen.getByRole("heading", { name: "1 place flagged as outside the idea" })).toBeVisible();
  expect(screen.getByRole("listitem")).toHaveTextContent(reason);
  await userEvent.click(screen.getByRole("button", { name: "Line 6" }));
  expect(drawn.shown).toEqual([6]);
});
