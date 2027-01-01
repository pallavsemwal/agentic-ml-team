// What the API answers, as `src/agentic_ml_team/ui/views.py` and its neighbours build it. The
// replies in test/replies/ were recorded from the real API, and the type check compares them with
// what is here.

export type Score = { metric: string; label: string; value: number };

export type Run = {
  id: string;
  run_key: string;
  dataset: string;
  version: string;
  status: string;
  state: string;
  driven: boolean;
  problem: string | null;
  brief: string;
  score: Score | null;
  cost_usd: number;
  budget_usd: number;
  attempt: number;
  started: string;
  trains_on: string | null;
};

export type Request = {
  id: number;
  run_id: string;
  run_key: string;
  gate: string;
  subject: string;
  what: string;
  why: string | null;
  asked: string;
  expires: string | null;
  answer: string;
  opens_test_set: boolean;
  how: string;
};

export type Pending = Request & {
  cost_usd: number | null;
  champion: string | number | null;
  hypothesis: string | null;
};

export type Fact = { name: string; value: string };
export type Now = {
  step: string | null;
  title: string;
  round: number | null;
  seconds: number | null;
  doing: string;
};

export type Rules = {
  target: string;
  metric: string;
  label: string;
  n_folds: number;
  n_seeds: number;
  group_column: string | null;
  frozen: string;
};

export type DatasetVersion = {
  version: string;
  rules: Rules | null;
  opened: string | null;
  runs: number;
  tries: number;
  cost_usd: number;
  running: number;
  latest: string;
};
// `also`: other names that the same data was recorded under.
export type Dataset = { name: string; also: string[]; versions: DatasetVersion[] };

export type Session = {
  gpu: string;
  worker: string;
  run_cap_usd: number;
  month_cap_usd: number;
  gpu_cap_h: number;
  mlflow: boolean;
  refresh_s: number;
  idle_refresh_s: number;
  data: { name: string; path: string; retrieval: boolean }[];
};

export type Home = {
  waiting: Pending[];
  running: { run: Run; headline: string | null; now: Now | null; facts: Fact[] }[];
  latest: Run | null;
  datasets: Dataset[];
};

// What was made of a try, apart from its facts. Each is null if it was not recorded.
export type Assessment = {
  // False if it was worked out from the other records, as no entry of the notebook says it.
  recorded: boolean;
  summary: string;
  at: string | null;
  guess: boolean;
  written_by_run: string | null;
  cause: string | null;
  cause_said: string | null;
  status: string | null;
  status_said: string | null;
  evidence: string[];
};
export type Prediction = {
  slice: string;
  direction: string;
  cites: string[];
  change: number | null;
  held: boolean | null;
};
export type Duplicates = {
  flagged: boolean;
  matches: {
    run_id: string;
    proposal: string;
    similarity: number | null;
    status: string | null;
    status_said: string | null;
  }[];
};
export type Judged = {
  assessment: Assessment | null;
  prediction: Prediction | null;
  duplicates: Duplicates | null;
};

export type HistoryTry = Judged & {
  run_id: string;
  run_key: string;
  version: string;
  run_started: string;
  name: string;
  round: number;
  type: string;
  hypothesis: string;
  tested: boolean;
  state: string;
  meaning: string | null;
  reason: string | null;
  metric: string;
  gain: number | null;
  se: number | null;
  others: { label: string; gain: number | null }[];
  flagged: number | null;
  cost_usd: number | null;
  at: string;
};
export type History = { tries: HistoryTry[] };

export type Entry = {
  id: number;
  at: string;
  attempt: number;
  kind: string;
  step: string;
  status: string | null;
  summary: string;
  private_note: string | null;
  details: string | null;
  guess: boolean;
  judgement: boolean;
};
export type FoundEntry = Entry & { experiment: number; run_key: string };
export type DatasetNotebook = {
  entries: (FoundEntry & { run_id: string; try_name: string })[];
  total: number;
};

export type Version = {
  name: string;
  also: string[];
  version: string;
  data_hash: string;
  rules: Rules | null;
  thresholds: {
    metric: string;
    label: string;
    value: number;
    seed_noise: number | null;
    seeds: number | null;
  }[];
  test_set: {
    opened: string | null;
    scores: {
      run_id: string;
      run_key: string;
      label: string;
      of_baseline: boolean;
      value: number;
    }[];
  };
  runs: (Run & { tries: number; ideas: number; rounds: number; champion: number | null })[];
};

export type GraphNode = {
  id: string;
  title: string;
  who: string;
  status: string;
  note: string;
  seconds: number | null;
  cost_usd: number | null;
  times: number;
};
export type Graph = { nodes: GraphNode[]; edges: { source: string; target: string }[] };

export type Round = {
  number: number;
  proposal: string | null;
  nomination: boolean;
  hypothesis: string | null;
  outcome: string | null;
  headline: string | null;
  graph: Graph;
};

export type Item = {
  round: number | null;
  name: string;
  what: string;
  state: string;
  score: number | null;
  gain: number | null;
  fits: number;
  planned: number;
  builds_on: string | null;
  idea: string | null;
};

export type Idea = Judged & {
  name: string;
  type: string;
  round: number;
  hypothesis: string;
  max_cost_usd: number;
  gated_actions: string[];
  refused: boolean;
  state: string;
};

export type ChartRow = {
  label: string;
  who?: string;
  value?: number;
  low?: number;
  high?: number;
  se?: number;
  rate?: number;
  elsewhere?: number | null;
  rows?: number;
  at?: string;
};
export type ChartData = {
  kind: string;
  title: string;
  rows: ChartRow[];
  spans: { label: string; low: number; high: number }[];
  lines: { at: number; name?: string }[];
};

export type RunPage = {
  run: Run;
  reused: string | null;
  outcome: string;
  facts: Fact[];
  headline: string | null;
  champion: number | null;
  accepted: number;
  ruled: number;
  now: Now | null;
  activity: { at: string; text: string }[];
  job: string | null;
  waiting: Request[];
  setup: Graph;
  rounds: Round[];
  ended: string | null;
  metric: { name: string; label: string };
  explores: boolean;
  bar: number | null;
  min_gain: number | null;
  experiments: Item[];
  ideas: Idea[];
  chart: ChartData | null;
  problems: number;
  attempts: { number: number; state: string; reason: string | null }[];
  cut_off: string | null;
};

export type Call = {
  id: string;
  agent: string;
  number: number;
  status: string;
  model: string;
  cost_usd: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  started: string;
  seconds: number | null;
  problem: string | null;
};
export type CallTexts = {
  reply: string | null;
  prompt: string;
  reasoning: string | null;
  reply_schema: string;
};

export type Pick = { who: string; proposal: string | null; nominates: boolean; reason: string };
export type BuildTry = {
  attempt_id: string;
  number: number;
  status: string;
  summary: string;
  problem: string | null;
  diff: string;
  fix: string | null;
  after_a_failure: boolean;
};
export type Explained = {
  headline: string;
  checks: { name: string; passed: boolean | null; measured: string; needed: string }[];
};
export type Review = {
  answers: { title: string; question: string; answer: string; reason: string }[];
  concerns: { kind: string; severity: string; what: string; quote: string | null }[];
};
export type NodeDetail = {
  name: string;
  title: string;
  who: string;
  status: string;
  note: string;
  times: number;
  seconds: number | null;
  cost_usd: number | null;
  errors: string[];
  entries: Entry[];
  calls: Call[];
  proposals: (Idea & { reason: string | null; change: Record<string, string | undefined> })[] | null;
  picks: Pick[] | null;
  policy: { proposal: string; ruling: string; why: string }[] | null;
  requests: Request[] | null;
  builds: BuildTry[] | null;
  decision: Explained | null;
  review: Review | null;
};

export type Log = { text: string; cut: boolean };
export type JobLog = Log & { job: string | null };

export type StepRow = {
  name: string;
  status: string;
  started: string | null;
  seconds: number | null;
  times: number;
};
export type StepsTab = {
  attempts: {
    number: number;
    recorded: boolean;
    steps: StepRow[];
    loop: StepRow[];
    training: {
      preset: string;
      time_limit_s: number;
      train_s: number | null;
      reason: string | null;
      dropped_columns: string[];
    } | null;
  }[];
};
export type AgentsTab = { attempts: { number: number; cost_usd: number; calls: Call[] }[] };

export type Spread = {
  experiment: number;
  name: string;
  status: string;
  hypothesis: string;
  champion: number;
  ruling: string;
  note: string;
  cut_off: boolean;
  spread: ChartData;
  gains: ChartData;
  pairs: { seed: number; fold: number; champion: number; candidate: number; gain: number }[];
};
export type ScoresTab = { candidates: Spread[]; nothing: string };

export type GroupsTab = {
  diagnoses: {
    champion: number;
    experiment: number;
    summary: string;
    of_queries: boolean;
    note: string;
    findings: {
      id: string;
      where: string;
      kind: string;
      size: number;
      z: number;
      cause: string | null;
      scores: { label: string; value: number; elsewhere: number | null }[];
    }[];
    chart: ChartData | null;
  }[];
};
export type ChampionsTab = {
  champions: {
    champion: number;
    since: string;
    experiment: number;
    proposal: string;
    hypothesis: string;
    scores: { label: string; value: number; se: number }[];
  }[];
  chart: ChartData | null;
};

export type Job = {
  attempt_id: string;
  what: string;
  number: number;
  state: string;
  where: string;
  started: string;
  seconds: number | null;
  gpu_s: number | null;
  cost_usd: number;
  reason: string | null;
  experiment: number;
  seed: number | null;
  fold: number | null;
  train_s: number | null;
  cut_off: boolean;
  counts: boolean;
  scores: Record<string, number | undefined>;
};
export type FoldsTab = {
  summary: {
    done: number;
    total: number;
    failed: number;
    n_seeds: number;
    frozen_seeds: number;
    champion: number | null;
    cut_off: string | null;
    noise: {
      metric: string;
      label: string;
      mean: number;
      row_noise: number | null;
      seed_noise: number | null;
      se: number | null;
      reseed_gain: number | null;
    }[];
  } | null;
  metrics: { name: string; label: string }[];
  fits: Job[];
};
export type ProblemsTab = {
  problems: { at: string; attempt: number | null; what: string; detail: string }[];
  attempts: { number: number; state: string; reason: string | null; retry: boolean }[];
};
export type NotebookTab = { entries: FoundEntry[] };

export type DiffCheck = {
  recorded: boolean;
  checked: boolean;
  problem: string | null;
  flagged: number;
};
export type Refusal = {
  summary: string | null;
  because: string | null;
  repeats: string | null;
  earlier: {
    name: string;
    run_id: string;
    run_key: string;
    same_campaign: boolean;
    hypothesis: string;
    status: string;
    meaning: string;
    result: string | null;
  } | null;
  more: Record<string, string | undefined>;
};
export type Proposal = Idea & {
  reason: string | null;
  competing_explanation: string | null;
  explanation_kind: string | null;
  disproof: string | null;
  finding_ids: string[];
  change: Record<string, string | undefined>;
  builds_on: string;
  settings: { name: string; before: string; after: string }[];
  refusal: Refusal | null;
  let_through: {
    because: string | null;
    different: string | null;
    run_id: string | null;
    proposal: string | null;
    result: string | null;
  } | null;
};

export type Ruling = {
  round: number;
  nomination: boolean;
  outcome: string | null;
  explained: Explained | null;
  summary: string;
  gains: {
    metric: string;
    label: string;
    mean: number | null;
    se: number | null;
    t: number | null;
  }[];
};

export type TryPage = {
  run: Run;
  name: string;
  previous: string | null;
  next: string | null;
  proposal: Proposal | null;
  experiment: {
    id: string;
    number: number;
    status: string;
    meaning: string;
    reason: string | null;
    hypothesis: string;
    code_commit: string | null;
    config_hash: string | null;
    package: string | null;
  } | null;
  stages: Item[];
  metric: { name: string; label: string };
  scores: {
    metric: string;
    label: string;
    direction: string;
    value: number;
    champion: number | null;
    seeds: number[];
  }[];
  rulings: Ruling[];
  picks: { round: number; picks: Pick[] }[];
  notebook: Entry[];
  diff_check: DiffCheck;
  builds: BuildTry[];
  review: Review | null;
  jobs: Job[];
  errors: { what: string; detail: string }[];
  spread: Spread | null;
  totals: {
    compute_usd: number;
    agents_usd: number;
    gpu_s: number | null;
    jobs_s: number;
    jobs: number;
    retries: number;
    repairs: number;
    where: string[];
  };
  calls: Call[];
};

export type Flag = { start_line: number; end_line: number; reason: string };
export type CodeFile = {
  name: string;
  before: string | null;
  after: string | null;
  changed: boolean;
  flags: Flag[];
};
export type Code = {
  problem: string | null;
  against: string | null;
  options: { id: string; name: string }[];
  files: CodeFile[];
  check: DiffCheck;
};

export type Command = {
  id: string;
  name: string;
  args: string[];
  run_id: string | null;
  started: string;
  state: string;
  exit_code: number | null;
  ended: string | null;
};
