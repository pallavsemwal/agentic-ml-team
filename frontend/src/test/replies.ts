// The API's replies to the made-up records of tests/made_up.py, recorded by
// tests/test_ui_replies.py. Each has its type here, so `npm run check` fails when the API and
// types.ts differ.
import type * as Is from "../types";
import agents from "./replies/agents.json";
import build from "./replies/build.json";
import call from "./replies/call.json";
import champions from "./replies/champions.json";
import codeNone from "./replies/code-none.json";
import code from "./replies/code.json";
import critique from "./replies/critique.json";
import notebookOfAll from "./replies/dataset-notebook.json";
import dataset from "./replies/dataset.json";
import folds from "./replies/folds.json";
import groups from "./replies/groups.json";
import history from "./replies/history.json";
import home from "./replies/home.json";
import lead from "./replies/lead.json";
import log from "./replies/log.json";
import notebook from "./replies/notebook.json";
import problems from "./replies/problems.json";
import propose from "./replies/propose.json";
import run from "./replies/run.json";
import scores from "./replies/scores.json";
import steps from "./replies/steps.json";
import tryBare from "./replies/try-bare.json";
import tryBaseline from "./replies/try-baseline.json";
import tryFailed from "./replies/try-failed.json";
import tryOlder from "./replies/try-older.json";
import tryRefused from "./replies/try-refused.json";
import tried from "./replies/try.json";
import version from "./replies/version.json";

export const replies = {
  agents: agents satisfies Is.AgentsTab,
  build: build satisfies Is.NodeDetail,
  call: call satisfies Is.CallTexts,
  champions: champions satisfies Is.ChampionsTab,
  code: code satisfies Is.Code,
  codeNone: codeNone satisfies Is.Code,
  critique: critique satisfies Is.NodeDetail,
  dataset: dataset satisfies Is.Dataset,
  folds: folds satisfies Is.FoldsTab,
  groups: groups satisfies Is.GroupsTab,
  history: history satisfies Is.History as Is.History,
  home: home satisfies Is.Home as Is.Home,
  lead: lead satisfies Is.NodeDetail,
  log: log satisfies Is.JobLog,
  notebook: notebook satisfies Is.NotebookTab,
  notebookOfAll: notebookOfAll satisfies Is.DatasetNotebook,
  problems: problems satisfies Is.ProblemsTab,
  propose: propose satisfies Is.NodeDetail,
  run: run satisfies Is.RunPage as Is.RunPage,
  scores: scores satisfies Is.ScoresTab,
  steps: steps satisfies Is.StepsTab,
  tried: tried satisfies Is.TryPage as Is.TryPage,
  tryBare: tryBare satisfies Is.TryPage,
  tryBaseline: tryBaseline satisfies Is.TryPage,
  tryFailed: tryFailed satisfies Is.TryPage,
  tryOlder: tryOlder satisfies Is.TryPage,
  tryRefused: tryRefused satisfies Is.TryPage,
  version: version satisfies Is.Version,
};

export const RUN = replies.run.run.id;
export const OTHER = replies.version.runs.find((one) => one.id !== RUN)?.id ?? "";

const session: Is.Session = {
  gpu: "a made-up GPU", worker: "local", run_cap_usd: 30, month_cap_usd: 60, gpu_cap_h: 8,
  mlflow: false, refresh_s: 3, idle_refresh_s: 20,
  data: [{ name: "recipes", path: "data/recipes", retrieval: true }],
};
const at = `/runs/${RUN}`;

/** What the server answers on each path. A test may say otherwise for some. */
export const answers: Record<string, unknown> = {
  "/session": session,
  "/commands": { commands: [] },
  "/home": replies.home,
  "/datasets/recipes": replies.dataset,
  "/datasets/recipes/history": replies.history,
  "/datasets/recipes/notebook": replies.notebookOfAll,
  "/datasets/recipes/versions/c0c0c0c0": replies.version,
  [at]: replies.run,
  [`${at}/rounds/1/nodes/lead`]: replies.lead,
  [`${at}/rounds/1/nodes/propose`]: replies.propose,
  [`${at}/rounds/1/nodes/build`]: replies.build,
  [`${at}/rounds/1/nodes/critique`]: replies.critique,
  [`${at}/log`]: replies.log,
  [`${at}/tabs/steps`]: replies.steps,
  [`${at}/tabs/agents`]: replies.agents,
  [`${at}/tabs/scores`]: replies.scores,
  [`${at}/tabs/groups`]: replies.groups,
  [`${at}/tabs/champions`]: replies.champions,
  [`${at}/tabs/folds`]: replies.folds,
  [`${at}/tabs/problems`]: replies.problems,
  [`${at}/tabs/notebook`]: replies.notebook,
  [`${at}/tries/P1`]: replies.tried,
  [`${at}/tries/P2`]: replies.tryRefused,
  [`${at}/tries/P3`]: replies.tryBare,
  [`${at}/tries/P4`]: replies.tryFailed,
  [`/runs/${OTHER}/tries/P4`]: replies.tryOlder,
  [`${at}/tries/baseline`]: replies.tryBaseline,
  [`${at}/tries/P1/code`]: replies.code,
  [`${at}/tries/P2/code`]: replies.codeNone,
  [`${at}/tries/P3/code`]: replies.codeNone,
  [`${at}/tries/P4/code`]: replies.codeNone,
  [`${at}/tries/baseline/code`]: replies.codeNone,
};
