// The only part of the app that loads Monaco, so it is loaded only on the page of a try.
// Of its features, only those that reading a diff needs.
import * as monaco from "monaco-editor/editor/editor.api";
import "monaco-editor/features/codicon/register";
import "monaco-editor/features/diffEditor/register";
import "monaco-editor/features/find/register";
import "monaco-editor/languages/definitions/python/register";
import EditorWorker from "monaco-editor/editor/editor.worker?worker";
import { useEffect, useRef, useState } from "react";
import { count } from "../format";
import { useTheme } from "../theme";
import type { CodeFile, Flag } from "../types";

self.MonacoEnvironment = { getWorker: () => new EditorWorker() };

// Enough for settings files. Monaco's own JSON support needs another worker.
monaco.languages.register({ id: "settings", extensions: [".json"] });
monaco.languages.setMonarchTokensProvider("settings", {
  tokenizer: {
    root: [
      [/"(?:[^"\\]|\\.)*"(?=\s*:)/, "type"],
      [/"(?:[^"\\]|\\.)*"/, "string"],
      [/-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?/, "number"],
      [/\b(?:true|false|null)\b/, "keyword"],
    ],
  },
});

/** A colour of the page. The build shortens #ffffff to #fff, which Monaco does not take. */
function colour(name: string): string {
  const found = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return found.replace(/^#(.)(.)(.)$/, "#$1$1$2$2$3$3");
}

function paint(dark: boolean): void {
  monaco.editor.defineTheme("mlteam", {
    base: dark ? "vs-dark" : "vs",
    inherit: true,
    rules: [],
    colors: {
      "editor.background": colour("--surface"),
      "editorGutter.background": colour("--surface"),
      "editorLineNumber.foreground": colour("--ink-2"),
      "diffEditor.insertedTextBackground": dark ? "#3fb95030" : "#1a7f3728",
      "diffEditor.insertedLineBackground": dark ? "#3fb95018" : "#1a7f3714",
      "diffEditor.removedTextBackground": dark ? "#f8514934" : "#cf222e26",
      "diffEditor.removedLineBackground": dark ? "#f851491a" : "#cf222e12",
    },
  });
  monaco.editor.setTheme("mlteam");
}

const language = (name: string) =>
  name.endsWith(".py") ? "python" : name.endsWith(".json") ? "settings" : "plaintext";

const COMMON = {
  readOnly: true,
  domReadOnly: true,
  automaticLayout: true,
  fontFamily: "'JetBrains Mono Variable', ui-monospace, monospace",
  fontSize: 12.5,
  lineHeight: 20,
  minimap: { enabled: false },
  scrollBeyondLastLine: false,
  scrollbar: { alwaysConsumeMouseWheel: false },
  renderLineHighlight: "none",
  glyphMargin: true,
  contextmenu: false,
  links: false,
  hover: { enabled: "off" },
  stickyScroll: { enabled: false },
  // Tab goes on to what is after the code, as on the rest of the page.
  tabFocusMode: true,
} satisfies monaco.editor.IEditorOptions & monaco.editor.IGlobalEditorOptions;

export default function CodeDiff({ file, whole }: { file: CodeFile; whole: boolean }) {
  const box = useRef<HTMLDivElement>(null);
  const shown = useRef<monaco.editor.ICodeEditor | null>(null);
  const [height, setHeight] = useState(480);
  const { dark } = useTheme();
  const alone = whole || !file.changed;

  useEffect(() => paint(dark), [dark]);

  useEffect(() => {
    if (!box.current) return;
    const kind = language(file.name);
    const after = monaco.editor.createModel(file.after ?? "", kind);
    const before = monaco.editor.createModel(file.before ?? "", kind);
    let close: () => void;
    let editor: monaco.editor.ICodeEditor;
    if (alone) {
      const plain = monaco.editor.create(box.current, { ...COMMON, model: after, ariaLabel: file.name });
      editor = plain;
      close = () => plain.dispose();
    } else {
      const both = monaco.editor.createDiffEditor(box.current, {
        ...COMMON,
        originalEditable: false,
        renderSideBySide: true,
        useInlineViewWhenSpaceIsLimited: true,
        renderSideBySideInlineBreakpoint: 820,
        hideUnchangedRegions: { enabled: true, contextLineCount: 4, minimumLineCount: 3 },
        renderOverviewRuler: false,
        originalAriaLabel: `${file.name} before`,
        modifiedAriaLabel: `${file.name} after`,
      });
      both.setModel({ original: before, modified: after });
      editor = both.getModifiedEditor();
      close = () => both.dispose();
    }
    shown.current = editor;
    mark(editor, file.flags);
    const fit = () => setHeight(Math.min(680, Math.max(160, editor.getContentHeight() + 8)));
    const fitted = editor.onDidContentSizeChange(fit);
    fit();
    return () => {
      shown.current = null;
      fitted.dispose();
      close();
      before.dispose();
      after.dispose();
    };
  }, [file, alone]);

  return (
    <>
      {file.flags.length > 0 && (
        <div className="flags">
          <h3>{count(file.flags.length, "place")} flagged as outside the idea</h3>
          <ul>
            {file.flags.map((flag, at) => (
              <li key={at}>
                <button
                  type="button"
                  className="link"
                  onClick={() => {
                    shown.current?.revealLineInCenter(flag.start_line);
                    shown.current?.setPosition({ lineNumber: flag.start_line, column: 1 });
                    shown.current?.focus();
                  }}
                >
                  {lines(flag)}
                </button>{" "}
                {flag.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
      <div ref={box} className="code" style={{ height }} data-testid="code" />
    </>
  );
}

export function lines({ start_line, end_line }: Flag): string {
  return start_line === end_line ? `Line ${start_line}` : `Lines ${start_line} to ${end_line}`;
}

/** Colours the flagged lines, and says below them why. The reason is an agent's text or ours, and
 * is set as text. */
function mark(editor: monaco.editor.ICodeEditor, flags: Flag[]): void {
  editor.createDecorationsCollection(
    flags.map((flag) => ({
      range: new monaco.Range(flag.start_line, 1, flag.end_line, 1),
      options: {
        isWholeLine: true,
        className: "flag-line",
        glyphMarginClassName: "flag-glyph",
        zIndex: 10,
      },
    })),
  );
  editor.changeViewZones((zones) => {
    for (const flag of flags) {
      const note = document.createElement("div");
      note.className = "flag-note";
      const text = document.createElement("span");
      text.textContent = `Flagged: ${flag.reason}`;
      note.append(text);
      zones.addZone({
        afterLineNumber: flag.end_line,
        heightInLines: 1 + Math.ceil(flag.reason.length / 90),
        domNode: note,
      });
    }
  });
}
