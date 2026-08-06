/**
 * VisionDiff API client.
 *
 * Types mirror the backend Pydantic schemas. They are hand-written for now and
 * will be replaced by `openapi-typescript` generation once the API surface stops
 * moving — the point of the canonical glossary is that these names never drift.
 */

const BASE = "/api/v1";

/** Structured error payload from `VisionDiffError`. */
export interface ApiErrorPayload {
  code: string;
  message: string;
  remedy: string | null;
}

export class ApiError extends Error {
  readonly code: string;
  readonly remedy: string | null;
  readonly status: number;

  constructor(status: number, payload: ApiErrorPayload) {
    super(payload.message);
    this.name = "ApiError";
    this.status = status;
    this.code = payload.code;
    this.remedy = payload.remedy;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });

  if (!response.ok) {
    let payload: ApiErrorPayload = {
      code: "unknown",
      message: `${response.status} ${response.statusText}`,
      remedy: null,
    };
    try {
      const body = await response.json();
      // FastAPI validation errors use `detail`; ours use the structured shape.
      if (typeof body?.code === "string") payload = body;
      else if (body?.detail)
        payload = { code: "validation_error", message: String(body.detail), remedy: null };
    } catch {
      // Keep the status-line fallback.
    }
    throw new ApiError(response.status, payload);
  }

  return response.json() as Promise<T>;
}

// --- health ------------------------------------------------------------------

export interface DependencyStatus {
  name: string;
  ok: boolean;
  detail: string;
  remedy: string;
}

export interface ReadinessResponse {
  ready: boolean;
  dependencies: DependencyStatus[];
}

export const getReadiness = () => request<ReadinessResponse>("/ready");

// --- hardware ----------------------------------------------------------------

export interface Gpu {
  index: number;
  name: string;
  total_vram_gb: number;
  free_vram_gb: number;
  used_vram_gb: number;
  driver_version: string;
  compute_capability: string;
  temperature_c: number | null;
  utilization_percent: number | null;
}

export interface Hardware {
  gpus: Gpu[];
  cuda_available: boolean;
  nvml_error: string;
  cpu_name: string;
  cpu_physical_cores: number;
  cpu_logical_cores: number;
  total_ram_gb: number;
  available_ram_gb: number;
  free_disk_gb: number;
  total_disk_gb: number;
  disk_path: string;
  ffmpeg_path: string;
  platform: string;
}

export const getHardware = () => request<Hardware>("/hardware");

// --- models ------------------------------------------------------------------

/** Mirrors `app.core.glossary.FitVerdict`. */
export type FitVerdict = "green" | "amber" | "red" | "unknown";

export interface FitEstimate {
  verdict: FitVerdict;
  headline: string;
  detail: string;
  required_vram_gb: number;
  required_total_gb: number;
  free_vram_gb: number;
  source: "lmstudio" | "analytical";
  confidence: string;
  fits_in_vram: boolean;
  estimated_slowdown: string;
}

export interface Model {
  key: string;
  qualified_key: string;
  /** `llm` | `vlm` | `embedding`. Embedding models never reach the UI. */
  model_type: string;
  variant: string;
  display_name: string;
  publisher: string;
  architecture: string;
  quantization: string;
  bits_per_weight: number | null;
  params: string;
  params_billions: number;
  size_bytes: number;
  size_gb: number;
  max_context_length: number;
  file_format: string;
  is_vision: boolean;
  supports_tools: boolean;
  is_loaded: boolean;
  loaded_context_length: number | null;
  available_variants: string[];
  source: string;
  is_downloaded: boolean;
  is_deletable: boolean;
  /** Why deletion is refused, e.g. bundled with LM Studio. Shown in the UI. */
  not_deletable_reason: string;
  family_name: string;
  released: string;
  license_name: string;
  fit: FitEstimate | null;
}

export interface ModelList {
  installed: Model[];
  available: Model[];
  installed_count: number;
  vision_count: number;
  excluded_embedding_count: number;
  /** True when the catalog fell back to the CLI because the server was down. */
  degraded: boolean;
}

export const getModels = (params?: { visionOnly?: boolean; contextLength?: number }) => {
  const query = new URLSearchParams();
  if (params?.visionOnly) query.set("vision_only", "true");
  if (params?.contextLength) query.set("context_length", String(params.contextLength));
  const suffix = query.toString() ? `?${query}` : "";
  return request<ModelList>(`/models${suffix}`);
};

export const getModelFit = (key: string, contextLength = 8192) =>
  request<FitEstimate & { key: string; context_length: number }>(
    `/models/${key}/fit?context_length=${contextLength}`,
  );

export interface DeletionPlan {
  key: string;
  path: string;
  size_bytes: number;
  size_gb: number;
  is_directory: boolean;
  warning: string;
}

export const getDeletionPlan = (key: string) =>
  request<DeletionPlan>(`/models/${key}/deletion-plan`);

export const deleteModel = (key: string) =>
  request<{ key: string; deleted: boolean; path: string; freed_gb: number }>(
    `/models/${key}?confirm=true`,
    { method: "DELETE" },
  );

export const unloadAll = () =>
  request<{ unloaded: string[]; count: number }>("/models/unload-all", { method: "POST" });

export const startDownload = (key: string, sizeBytes = 0) =>
  request<{ key: string; started: boolean }>("/models/download", {
    method: "POST",
    body: JSON.stringify({ key, size_bytes: sizeBytes }),
  });

// There is no download-progress call: LM Studio's documented status endpoint
// 404s on the shipping build. Completion is detected by the Model appearing in
// the installed catalog.

// --- datasets ----------------------------------------------------------------

/** Mirrors `app.core.glossary.TaskType`. */
export type TaskType =
  | "ocr_text"
  | "doc_vqa"
  | "chart_qa"
  | "counting"
  | "vqa_mcq"
  | "vqa_open"
  | "caption"
  | "json_extract"
  | "grounding_bbox";

/** Labels for Task Types. The values themselves are the canonical vocabulary. */
export const TASK_TYPE_LABELS: Record<TaskType, string> = {
  ocr_text: "OCR",
  doc_vqa: "Document Q&A",
  chart_qa: "Chart Q&A",
  counting: "Counting",
  vqa_mcq: "Multiple choice",
  vqa_open: "Open Q&A",
  caption: "Caption",
  json_extract: "JSON extraction",
  grounding_bbox: "Grounding",
};

export interface Dataset {
  slug: string;
  version: string;
  name: string;
  description: string;
  task_types: string[];
  sample_count: number;
  license_name: string;
  license_url: string;
  attribution: string;
  source_url: string;
  /** SHA-256 over the manifest and every Sample. Part of every Run Fingerprint. */
  content_hash: string;
  is_builtin: boolean;
  thumbnail: string;

  /**
   * Runs and Comparisons recorded against this Dataset.
   *
   * Nonzero locks it. The content hash covers the manifest, so it is inside the
   * Fingerprint of everything measured here, and a rename would leave those
   * describing a Dataset that no longer exists.
   */
  measurement_count: number;
  /** Whether Edit and Delete are offered at all. */
  is_editable: boolean;
  /** Why not, in the words the tooltip shows. Empty when it is editable. */
  not_editable_reason: string;
}

export interface DatasetList {
  datasets: Dataset[];
  total_samples: number;
  /** Directory name → why it could not be loaded. Shown, never swallowed. */
  rejected: Record<string, string>;
}

export interface DatasetSample {
  sample_id: string;
  ordinal: number;
  task_type: string;
  prompt: string;
  images: string[];
  ground_truth: unknown;
  choices: string[] | null;
  tags: string[];
  difficulty: string;
}

export interface SampleList {
  slug: string;
  samples: DatasetSample[];
  total: number;
  offset: number;
  limit: number;
}

export const getDatasets = () => request<DatasetList>("/datasets");

export const syncDatasets = () => request<DatasetList>("/datasets/sync", { method: "POST" });

export const getSamples = (
  slug: string,
  params: { offset?: number; limit?: number; difficulty?: string; taskType?: string } = {},
) => {
  const query = new URLSearchParams();
  if (params.offset) query.set("offset", String(params.offset));
  if (params.limit) query.set("limit", String(params.limit));
  if (params.difficulty) query.set("difficulty", params.difficulty);
  if (params.taskType) query.set("task_type", params.taskType);
  const suffix = query.toString() ? `?${query}` : "";
  return request<SampleList>(`/datasets/${slug}/samples${suffix}`);
};

/** Image URL for a Sample. Served by the API, not as a static mount. */
export const sampleImageUrl = (slug: string, path: string) =>
  `${BASE}/datasets/${slug}/image?path=${encodeURIComponent(path)}`;

export interface ImportRequest {
  path: string;
  slug: string;
  name?: string;
  description?: string;
  license_name?: string;
  license_url?: string;
  attribution?: string;
}

export interface ImportReport {
  slug: string;
  source: string;
  ok: boolean;
  valid_samples: number;
  task_types: string[];
  errors: { line: number; message: string }[];
  error_count: number;
  warnings: string[];
  total_image_mb: number;
  imported: boolean;
}

export const validateImport = (body: ImportRequest) =>
  request<ImportReport>("/datasets/validate", { method: "POST", body: JSON.stringify(body) });

export const importDataset = (body: ImportRequest) =>
  request<ImportReport>("/datasets/import", { method: "POST", body: JSON.stringify(body) });

// --- the folder picker ----------------------------------------------------------

export interface DirectoryEntry {
  name: string;
  path: string;
  /**
   * Whether this folder holds an `images/` directory and a ground-truth file.
   *
   * A hint for the eye while browsing, never a verdict. **Check** is what
   * validates, and it reads every row.
   */
  looks_importable: boolean;
}

export interface DirectoryListing {
  path: string;
  /** The directory above, or empty at a root — where "up" would loop in place. */
  parent: string;
  /** Drive letters on Windows, `/` and home elsewhere. Always present. */
  roots: DirectoryEntry[];
  entries: DirectoryEntry[];
  truncated: boolean;
}

/**
 * Subdirectories of one directory, for the import screen's folder picker.
 *
 * The browser cannot do this itself, which is the whole reason it is an
 * endpoint: `webkitdirectory` and the File System Access API both withhold the
 * absolute path, and the import API takes one. VisionDiff already reads and
 * deletes files on this machine, so listing folder names is strictly less
 * capability than it has — but it is still names only, never contents.
 */
export const browseDirectories = (path = "") =>
  request<DirectoryListing>(`/filesystem/directories?path=${encodeURIComponent(path)}`);

/**
 * What an edit may change: how an imported Dataset is *described*.
 *
 * Ground Truth, Samples and images are absent on purpose. They are what a Run
 * measured, and the case for a Verdict rests on their not moving underneath it.
 * A Dataset whose answers are wrong is deleted and re-imported from a corrected
 * source — honestly a different Dataset, because it produces different Scores.
 */
export interface DatasetEdit {
  name: string;
  description: string;
  license_name: string;
  license_url: string;
  attribution: string;
}

/**
 * Rewrite an imported Dataset's manifest.
 *
 * Refused for a built-in and refused once anything has been measured against it;
 * `is_editable` says which up front so the UI can explain rather than fail.
 */
export const editDataset = (slug: string, body: DatasetEdit) =>
  request<Dataset>(`/datasets/${slug}`, { method: "PATCH", body: JSON.stringify(body) });

/**
 * Remove an imported Dataset from disk and from the index. Real files.
 *
 * Guarded the way model deletion is: an explicit confirm, containment re-checked
 * immediately before removal, and a flat refusal for anything not imported.
 */
export const deleteDataset = (slug: string) =>
  request<{ slug: string; deleted: boolean; samples_deleted: number; path: string }>(
    `/datasets/${slug}?confirm=true`,
    { method: "DELETE" },
  );

// --- runs ---------------------------------------------------------------------

/** Mirrors `app.core.glossary.RunStatus`. */
export type RunStatus =
  | "queued"
  | "preflight"
  | "loading"
  | "warming_up"
  | "inferring"
  | "unloading"
  | "scoring"
  | "completed"
  | "failed"
  | "cancelled";

export const TERMINAL_RUN_STATUSES: readonly RunStatus[] = ["completed", "failed", "cancelled"];

export interface Scorecard {
  sample_count?: number;
  mean_score?: number;
  pass_rate?: number;
  /** Samples cut off at `max_tokens` before the model answered. Not wrong answers. */
  truncated_count?: number;
  reasoning_sample_count?: number;
  /** What the model spent to answer — a property worth comparing, not a config detail. */
  mean_tokens_out?: number;
  max_tokens_out?: number;
  mean_reasoning_tokens?: number;
  max_reasoning_tokens?: number;
  token_budget?: number;
  by_task_type?: Record<string, number>;
  by_difficulty?: Record<string, number>;
  scorers?: Record<string, string>;
}

/**
 * Decode parameters, chosen per run.
 *
 * These are the run's conditions, not app policy. They are fingerprinted, so two
 * runs at different settings are correctly not interchangeable, and they are
 * shown in the report's provenance so a result always states what it was measured
 * under. Both sides of a comparison must share them, which is why they belong to
 * the run rather than to the model.
 */
export interface RunParameters {
  temperature: number;
  seed: number;
  max_tokens: number;
  context_length: number;
  top_k: number;
  top_p: number;
  min_p: number;
  repeat_penalty: number;
  reasoning_effort: ReasoningEffort;
}

/**
 * How hard the model is asked to think first. LM Studio's own values — it rejects
 * anything else — with `default` meaning the field is not sent at all.
 *
 * Most models honour only off/on, so everything above `none` collapses to "think".
 * The model's real granularity is its `reasoning.allowed_options`.
 */
export type ReasoningEffort = "default" | "none" | "minimal" | "low" | "medium" | "high" | "xhigh";

export const DEFAULT_RUN_PARAMETERS: RunParameters = {
  temperature: 0,
  seed: 1234,
  max_tokens: 4096,
  context_length: 16384,
  // Inert: no top-k, no nucleus, no minimum probability. A default that does
  // nothing is one nobody has to account for when reading a score.
  top_k: 0,
  top_p: 1,
  min_p: 0,
  // The one active default, and it is measured rather than conventional. Greedy
  // decoding with no penalty lets a reasoning model repeat itself until its
  // budget is gone and it answers nothing at all.
  repeat_penalty: 1.1,
  reasoning_effort: "default",
};

/**
 * Tokens the backend reserves for the prompt when checking the budget against the
 * context. Mirrored here so the form can say what is wrong before the request.
 */
export const PROMPT_HEADROOM_TOKENS = 1024;

export interface Run {
  id: string;
  /**
   * The first eight characters of `id`, as a handle a person can match by eye.
   *
   * Nothing else does the job: `run_seq` counts runs sharing a *fingerprint*, so
   * two runs at different settings are both `#1`, and the model, dataset and
   * date are identical across an afternoon of re-runs.
   */
  short_id: string;
  status: RunStatus;
  /** SHA-256 run identity. Same inputs, same fingerprint — see the report's provenance. */
  fingerprint: string;
  run_seq: number;
  error_message: string;

  /**
   * The comparison this run was *created* for. Provenance only — a run outlives
   * it and can be reused as a side of any number of later comparisons.
   */
  comparison_id: string | null;
  role: "baseline" | "candidate" | null;

  /**
   * How many comparisons currently use this run as a side.
   *
   * Shown before deleting one: those comparisons keep their verdict and their
   * transitions, which stay true of the measurements that were taken, and lose
   * only this side's raw answers.
   */
  comparison_count: number;

  model_key: string;
  model_display_name: string;
  model_quantization: string;
  model_params: string;

  dataset_slug: string;
  dataset_version: string;
  sample_count: number;

  temperature: number;
  seed: number;
  max_tokens: number;
  context_length: number;
  top_k: number;
  top_p: number;
  min_p: number;
  repeat_penalty: number;
  reasoning_effort: ReasoningEffort;

  mean_score: number;
  pass_count: number;
  fail_count: number;
  error_count: number;
  mean_latency_ms: number;
  mean_ttft_ms: number;
  mean_tokens_per_second: number;
  /**
   * Peak whole-card VRAM during inference, and the level before the model
   * loaded. Zero means *not measured* — no NVIDIA driver — which the scorecard
   * shows as a dash rather than as 0 GB.
   */
  peak_vram_bytes: number;
  baseline_vram_bytes: number;
  total_wall_clock_ms: number;

  scorecard: Scorecard;
  environment: Record<string, unknown>;

  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface CreateRunRequest {
  model_key: string;
  dataset_slug: string;
  temperature?: number;
  seed?: number;
  max_tokens?: number;
  context_length?: number;
  top_k?: number;
  top_p?: number;
  min_p?: number;
  repeat_penalty?: number;
  reasoning_effort?: ReasoningEffort;
}

export interface RunnerState {
  busy: boolean;
  run_id: string | null;
  model_key: string | null;
  detail: string;
  since: string | null;
}

export const getRunnerState = () => request<RunnerState>("/runs/state");

export const createRun = (body: CreateRunRequest) =>
  request<Run>("/runs", { method: "POST", body: JSON.stringify(body) });

export const getRuns = (limit = 50) =>
  request<{ runs: Run[]; total: number }>(`/runs?limit=${limit}`);

export const getRun = (runId: string) => request<Run>(`/runs/${runId}`);

export const cancelRun = (runId: string) =>
  request<{ run_id: string; cancelled: boolean; reason?: string }>(`/runs/${runId}/cancel`, {
    method: "POST",
  });

/**
 * Permanently removes the Run, every Prediction under it, and every Comparison
 * built on it.
 *
 * A comparison is a statement about two runs; with one gone it can no longer
 * show its sample explorer, re-derive its interval or export a report — so it
 * goes too, and `comparisons_deleted` says how many. The *other* run of each is
 * kept: that one is a measurement in its own right and can serve a later
 * comparison.
 */
export const deleteRun = (runId: string) =>
  request<{
    run_id: string;
    deleted: boolean;
    predictions_deleted: number;
    comparisons_deleted: number;
  }>(`/runs/${runId}?confirm=true`, { method: "DELETE" });

/**
 * Permanently removes every finished Run, and every comparison built on one.
 *
 * Only a run still executing is left alone. Comparisons used to be held back
 * too, so this control could not strip a stored verdict of its evidence — a
 * protection that stopped meaning anything once deleting a single run took its
 * comparisons with it.
 */
export const deleteAllRuns = () =>
  request<{ deleted: number; comparisons_deleted: number; kept_running: number }>(
    "/runs?confirm=true",
    {
      method: "DELETE",
    },
  );

export interface RunPrediction {
  sample_id: string;
  ordinal: number;
  task_type: string;
  prompt: string;
  images: string[];
  ground_truth: unknown;
  raw_output: string;
  parsed_output: unknown;
  score: number;
  outcome: "pass" | "fail";
  scorer_name: string;
  score_detail: Record<string, unknown>;
  latency_ms: number;
  ttft_ms: number;
  tokens_out: number;
  difficulty: string;
  error_message: string;
}

export const getPredictions = (
  runId: string,
  params: { offset?: number; limit?: number; outcome?: string } = {},
) => {
  const query = new URLSearchParams();
  if (params.offset) query.set("offset", String(params.offset));
  if (params.limit) query.set("limit", String(params.limit));
  if (params.outcome) query.set("outcome", params.outcome);
  const suffix = query.toString() ? `?${query}` : "";
  return request<{
    run_id: string;
    predictions: RunPrediction[];
    total: number;
    offset: number;
    limit: number;
  }>(`/runs/${runId}/predictions${suffix}`);
};

/**
 * One progress event from the Run's SSE stream.
 *
 * Loosely typed on purpose: the payload varies by `type`, and the console reads
 * fields defensively rather than pretending a `sample` event and a `completed`
 * event share a shape.
 */
export interface RunEvent {
  run_id: string;
  seq: number;
  type: string;
  at: string;
  [key: string]: unknown;
}

/**
 * Subscribe to a Run's progress.
 *
 * The backend replays history before live events, so attaching late — or
 * refreshing mid-Run — still fills the console. Returns an unsubscribe function.
 */
export function subscribeToRun(
  runId: string,
  onEvent: (event: RunEvent) => void,
  onError?: () => void,
): () => void {
  const source = new EventSource(`${BASE}/runs/${runId}/events`);

  // The backend names each event after its type, so there is no default-typed
  // message to listen for. `onmessage` would never fire.
  const handler = (raw: MessageEvent<string>) => {
    try {
      onEvent(JSON.parse(raw.data) as RunEvent);
    } catch {
      // A malformed frame must not tear down a run that is otherwise streaming.
    }
  };

  for (const type of RUN_EVENT_TYPES) source.addEventListener(type, handler);
  source.onerror = () => {
    // EventSource retries on its own. A terminal event closes the stream from
    // the server side, which surfaces here once and should not be treated as a
    // failure — the caller decides, using the run's status.
    onError?.();
  };

  return () => source.close();
}

// --- comparisons ---------------------------------------------------------------

/** Mirrors `app.core.glossary.ComparisonStatus`. */
export type ComparisonStatus =
  | "queued"
  | "running_baseline"
  | "running_candidate"
  | "diffing"
  | "completed"
  | "failed"
  | "cancelled";

export const TERMINAL_COMPARISON_STATUSES: readonly ComparisonStatus[] = [
  "completed",
  "failed",
  "cancelled",
];

/** Mirrors `app.core.glossary.Verdict`. */
export type Verdict = "improvement" | "regression" | "no_change";

/** Mirrors `app.core.glossary.Transition`. The four cells of the matrix. */
export type Transition = "both_pass" | "both_fail" | "fixed" | "broke";

export interface RegressionMatrix {
  both_pass: number;
  both_fail: number;
  fixed: number;
  broke: number;
  /** Samples both runs answered. The denominator for every cell. */
  paired: number;
  /** Samples the two models disagreed on — the only ones carrying information. */
  discordant: number;
  /**
   * Two-sided exact McNemar p-value over `fixed` against `broke`.
   *
   * A different question from the confidence interval: that one asks how far the
   * mean score could have moved, this asks whether the split between what the
   * candidate fixed and what it broke is more lopsided than a coin.
   */
  discordant_p_value: number;
}

export interface Comparison {
  id: string;
  /**
   * The first eight characters of `id`, as a handle a person can match by eye.
   *
   * Same reason a run has one: four comparisons of the same pair over the same
   * dataset in an afternoon are identical in name, dataset and date, and
   * `run_seq` counts only those sharing a fingerprint.
   */
  short_id: string;
  status: ComparisonStatus;
  /** SHA-256 over both sides' fingerprints, in role order — A vs B is not B vs A. */
  fingerprint: string;
  run_seq: number;
  error_message: string;

  dataset_slug: string;
  dataset_version: string;
  sample_count: number;

  baseline: Run | null;
  candidate: Run | null;

  /** Whether each side was an existing run rather than one this comparison ran. */
  baseline_reused: boolean;
  candidate_reused: boolean;

  /**
   * Whether both sides decoded under identical conditions.
   *
   * Usually true. When it is not, the difference is a real confound the verdict
   * has to be read against, so `condition_differences` names the parameters
   * rather than leaving the reader to diff two provenance blocks by eye.
   */
  conditions_match: boolean;
  condition_differences: string[];

  verdict: Verdict | null;
  /** The verdict with its interval and denominator attached. Rendered verbatim. */
  verdict_summary: string;
  score_delta: number;
  ci_low: number;
  ci_high: number;
  ci_confidence: number;
  bootstrap_iterations: number;

  matrix: RegressionMatrix;

  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

/**
 * One half of a comparison: a model to run now, or a run already finished.
 *
 * Exactly one of `model_key` and `run_id` may be set. Reusing a finished run is
 * not a shortcut — a run *is* the measurement and it cost real GPU time — but it
 * gives up adjacency, since two runs recorded weeks apart saw whatever the
 * machine was doing at the time. The report says which sides were reused rather
 * than assuming the question away.
 *
 * `conditions` overrides the shared parameters for this side. Ignored when
 * `run_id` is given: a finished run already ran under conditions of its own.
 */
export interface ComparisonSideRequest {
  model_key?: string;
  run_id?: string;
  conditions?: RunParameters;
}

export interface CreateComparisonRequest extends Partial<RunParameters> {
  baseline: ComparisonSideRequest;
  candidate: ComparisonSideRequest;
  /** Optional when a side reuses a run — that run carries its own dataset. */
  dataset_slug?: string;
}

export const createComparison = (body: CreateComparisonRequest) =>
  request<Comparison>("/comparisons", { method: "POST", body: JSON.stringify(body) });

export const getComparisons = (limit = 50) =>
  request<{ comparisons: Comparison[]; total: number }>(`/comparisons?limit=${limit}`);

export const getComparison = (id: string) => request<Comparison>(`/comparisons/${id}`);

export const cancelComparison = (id: string) =>
  request<{ comparison_id: string; cancelled: boolean; reason?: string }>(
    `/comparisons/${id}/cancel`,
    { method: "POST" },
  );

/**
 * Permanently removes the comparison and its transitions. **The runs are kept.**
 *
 * A run is a measurement that cost minutes of GPU time and can be a side of any
 * number of later comparisons. Deleting a conclusion is cheap to redo; deleting
 * the evidence is not. The runs are detached and stay on the Runs page.
 */
export const deleteComparison = (id: string) =>
  request<{ comparison_id: string; deleted: boolean; runs_kept: number }>(
    `/comparisons/${id}?confirm=true`,
    { method: "DELETE" },
  );

/**
 * Permanently removes every finished comparison. **Every run is kept.**
 *
 * Safe for the same reason deleting one is: a verdict is a conclusion, cheap to
 * recompute from runs that stay exactly where they were. Only a comparison still
 * executing is held back.
 */
export const deleteAllComparisons = () =>
  request<{ deleted: number; kept_running: number; runs_kept: number }>(
    "/comparisons?confirm=true",
    { method: "DELETE" },
  );

/** One model's answer to one sample, as the transition explorer shows it. */
export interface TransitionSide {
  raw_output: string;
  parsed_output: unknown;
  score: number;
  outcome: "pass" | "fail";
  scorer_name: string;
  score_detail: Record<string, unknown>;
  latency_ms: number;
  ttft_ms: number;
  tokens_out: number;
  error_message: string;
}

export interface SampleTransition {
  sample_id: string;
  ordinal: number;
  task_type: string;
  prompt: string;
  images: string[];
  ground_truth: unknown;
  difficulty: string;

  transition: Transition;
  baseline_score: number;
  candidate_score: number;
  score_delta: number;
  /** Candidate minus baseline. Positive means the candidate was slower. */
  latency_delta_ms: number;

  baseline: TransitionSide | null;
  candidate: TransitionSide | null;
}

export const getSampleTransitions = (
  comparisonId: string,
  params: { offset?: number; limit?: number; transition?: Transition | "" } = {},
) => {
  const query = new URLSearchParams();
  if (params.offset) query.set("offset", String(params.offset));
  if (params.limit) query.set("limit", String(params.limit));
  if (params.transition) query.set("transition", params.transition);
  const suffix = query.toString() ? `?${query}` : "";
  return request<{
    comparison_id: string;
    samples: SampleTransition[];
    total: number;
    offset: number;
    limit: number;
  }>(`/comparisons/${comparisonId}/samples${suffix}`);
};

// --- history ---------------------------------------------------------------------

/** Which kinds of row the archive is showing. */
export type HistoryKind = "all" | "comparison" | "run";

/**
 * One row of the archive: a comparison or a run, never both.
 *
 * The two are interleaved by `at` rather than kept in separate lists — a
 * comparison and the runs it created happened seconds apart, and splitting them
 * makes the reader rebuild that ordering across two scrollbars.
 */
export interface HistoryEntry {
  kind: "comparison" | "run";
  id: string;
  at: string;
  comparison: Comparison | null;
  run: Run | null;
}

export interface HistoryPage {
  entries: HistoryEntry[];
  /** Rows matching the current filter. */
  total: number;
  offset: number;
  limit: number;
  /** Archive-wide totals, ignoring the filter, so the kind buttons hold still. */
  comparison_count: number;
  run_count: number;
}

export const getHistory = (
  params: { offset?: number; limit?: number; kind?: HistoryKind; q?: string } = {},
) => {
  const query = new URLSearchParams();
  if (params.offset) query.set("offset", String(params.offset));
  if (params.limit) query.set("limit", String(params.limit));
  if (params.kind && params.kind !== "all") query.set("kind", params.kind);
  if (params.q) query.set("q", params.q);
  const suffix = query.toString() ? `?${query}` : "";
  return request<HistoryPage>(`/history${suffix}`);
};

// --- the worked example -----------------------------------------------------------

export interface DemoState {
  loaded: boolean;
  run_count: number;
}

/**
 * The demo archive: two runs and the comparison between them, over a real
 * bundled dataset.
 *
 * Only the model *answers* are synthetic. The real scorers, differ, paired
 * bootstrap and McNemar produce everything downstream, so what is on screen is
 * the arithmetic that ships. Every row is named `DEMO …` and each run carries
 * `demo: true` in its provenance, so the label survives into an exported report
 * where no UI is left to add it.
 */
export const getDemoState = () => request<DemoState>("/demo");

export const loadDemo = () =>
  request<{ loaded: boolean; comparison_id: string; verdict: string }>("/demo", {
    method: "POST",
  });

export const clearDemo = () =>
  request<{ cleared: boolean; rows_deleted: number }>("/demo", { method: "DELETE" });

// --- reports --------------------------------------------------------------------

/** The three export formats. `html` is the self-contained one. */
export type ReportFormat = "html" | "json" | "csv";

/**
 * URL of one comparison's report.
 *
 * Deliberately a URL rather than a fetch: the browser already knows how to open
 * a document and how to save a download, and routing several megabytes of
 * base64-embedded thumbnails through `fetch` into a blob would buy nothing but a
 * second copy in memory. `<a href>` is the whole client.
 *
 * `download` forces a save rather than rendering. Only meaningful for `html` —
 * CSV is always sent as an attachment, and JSON is served as data.
 */
export const reportUrl = (comparisonId: string, format: ReportFormat, download = false) =>
  `${BASE}/comparisons/${comparisonId}/report.${format}${download ? "?download=true" : ""}`;

/**
 * One published object, in the shape a real S3 put describes it.
 *
 * `simulated` is always true and is rendered, not hidden: the key, the ETag and
 * the expiring URL are all computed the way the real ones are, which is exactly
 * why the label has to be there. A realistic key that quietly implied a real
 * bucket would be the dishonest version of this feature.
 */
export interface Publication {
  id: string;
  comparison_id: string;
  export_format: ReportFormat;
  /** Increments per comparison and format, and is carried in the key's path. */
  version: number;
  key: string;
  /** The key as an `s3://` address, which is how a key is normally quoted. */
  uri: string;
  /** MD5 of the body in quotes — what S3 returns for a single-part upload. */
  etag: string;
  size_bytes: number;
  /** Relative, signed and time-limited. Join it to the current origin. */
  url: string;
  uploaded_at: string | null;
  simulated: boolean;
  bucket: string;
}

export const publishReport = (comparisonId: string, format: ReportFormat = "html") =>
  request<Publication>(`/comparisons/${comparisonId}/publish`, {
    method: "POST",
    body: JSON.stringify({ export_format: format }),
  });

export const getPublications = (comparisonId: string) =>
  request<{ publications: Publication[]; total: number }>(
    `/comparisons/${comparisonId}/publications`,
  );

// --- cached comparisons -----------------------------------------------------------

/** A finished comparison that already answers the question being set up. */
export interface CachedComparison {
  id: string;
  short_id: string;
  run_seq: number;
  verdict: Verdict | null;
  verdict_summary: string;
  score_delta: number;
  created_at: string;
}

/**
 * What running this comparison would be, and whether it has been run before.
 *
 * A match is not a reason to refuse. Re-running the same pair is how a model's
 * run-to-run variance gets measured, and the next one takes `next_run_seq`
 * rather than overwriting anything — so the banner offers both.
 */
export interface ComparisonPreview {
  fingerprint: string;
  baseline_fingerprint: string;
  candidate_fingerprint: string;
  cached: CachedComparison[];
  next_run_seq: number;
}

export const previewComparison = (body: CreateComparisonRequest) =>
  request<ComparisonPreview>("/comparisons/preview", {
    method: "POST",
    body: JSON.stringify(body),
  });

/** Every event type the executor publishes. Listened for individually. */
export const RUN_EVENT_TYPES = [
  "queued",
  "status",
  "preflight",
  "preflight_ok",
  "loading",
  "loaded",
  "warming_up",
  "warmed_up",
  "warmup_failed",
  "sample",
  "unloading",
  "scoring",
  "cancelling",
  "completed",
  "failed",
  "cancelled",
] as const;
