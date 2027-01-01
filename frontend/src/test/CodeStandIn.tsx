import type { CodeFile } from "../types";

/** In the place of the code view: what the page gave it. */
export default function CodeStandIn({ file, whole }: { file: CodeFile; whole: boolean }) {
  return (
    <figure aria-label={`${file.name}, ${whole ? "the final code" : "what changed"}`}>
      {!whole && <pre data-testid="before">{file.before}</pre>}
      <pre data-testid="after">{file.after}</pre>
    </figure>
  );
}
