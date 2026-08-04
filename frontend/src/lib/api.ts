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
