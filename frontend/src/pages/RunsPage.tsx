import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  CheckCircle2,
  ChevronRight,
  CircleSlash,
  Loader2,
  Play,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  ApiError,
  cancelRun,
  createRun,
  DEFAULT_RUN_PARAMETERS,
  deleteAllRuns,
  deleteRun,
  getDatasets,
  getModels,
  getRun,
  getPredictions,
  getRunnerState,
  getRuns,
  PROMPT_HEADROOM_TOKENS,
  TERMINAL_RUN_STATUSES,
  type Model,
  type ReasoningEffort,
  type Run,
  type RunParameters,
} from "@/lib/api";
import { PredictionTable } from "@/components/PredictionTable";
import { RunConsole } from "@/components/RunConsole";
import { RunScorecard } from "@/components/RunScorecard";
import { formatDuration } from "@/lib/format";

/**
 * Start a Run, watch it, read its Scorecard.
 *
 * A Run is one Model over one Dataset — the unit a Comparison is built from. The
 * two-sided Baseline-versus-Candidate view arrives in M4; this page is where its
 * machinery gets proven, and it stays useful afterwards for measuring a single
 * model or re-running one against itself to gauge non-determinism.
 *
 * Which Run is on screen lives in the URL (`#/runs/<id>`), so a refresh mid-run
 * returns to the console rather than to the form, and a finished Run is
 * linkable.
 */
export function RunsPage({
  section,
  onSectionChange,
}: {
  section: string;
  onSectionChange: (section: string) => void;
}) {
  return section ? (
    <div className="space-y-5">
      <BackLink label="All runs" onClick={() => onSectionChange("")} />
      <RunDetail runId={section} onDeleted={() => onSectionChange("")} />
    </div>
  ) : (
    <NewRun onStarted={(runId) => onSectionChange(runId)} />
  );
}

// --- new run ------------------------------------------------------------------

function NewRun({ onStarted }: { onStarted: (runId: string) => void }) {
  const [modelKey, setModelKey] = useState("");
  const [datasetSlug, setDatasetSlug] = useState("");

  const models = useQuery({
    queryKey: ["models", true],
    queryFn: () => getModels({ visionOnly: true }),
  });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: getDatasets });
  const runs = useQuery({
    queryKey: ["runs"],
    queryFn: () => getRuns(20),
    // Only polls while something is actually running, so an idle Runs page is
    // silent. This is what flips a row from "loading model…" to its final score
    // without anyone pressing refresh.
    refetchInterval: (query) =>
      query.state.data?.runs.some((run) => !TERMINAL_RUN_STATUSES.includes(run.status))
        ? 2000
        : false,
  });

  // Polled rather than streamed: this is a one-field answer that only has to be
  // right within a couple of seconds, and it must stay correct even when a run
  // was started from another browser tab.
  const runner = useQuery({
    queryKey: ["runner-state"],
    queryFn: getRunnerState,
    refetchInterval: 3000,
  });

  const installed: Model[] = models.data?.installed ?? [];

  // Preselect once the lists arrive, so the common case is one click. Keyed on
  // the query result rather than the derived array, which is a new object every
  // render and would re-fire the effect continuously.
  useEffect(() => {
    const first = models.data?.installed[0];
    if (!modelKey && first) setModelKey(first.key);
  }, [models.data, modelKey]);
  useEffect(() => {
    const first = datasets.data?.datasets[0];
    if (!datasetSlug && first) setDatasetSlug(first.slug);
  }, [datasets.data, datasetSlug]);

  const [params, setParams] = useState<RunParameters>(DEFAULT_RUN_PARAMETERS);

  const start = useMutation({
    mutationFn: () => createRun({ model_key: modelKey, dataset_slug: datasetSlug, ...params }),
    onSuccess: (run) => onStarted(run.id),
  });

  const selectedModel = installed.find((model) => model.key === modelKey);
  const selectedDataset = datasets.data?.datasets.find((set) => set.slug === datasetSlug);
  const busy = runner.data?.busy ?? false;
  const ready = Boolean(modelKey && datasetSlug) && !busy && !start.isPending;

  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-lg font-semibold text-ink-0">Runs</h1>
        <p className="mt-0.5 text-sm text-ink-2">
          One model over one dataset, scored against ground truth. Models run one at a time — never
          two at once, so latency measures the model rather than the queue.
        </p>
      </header>

      <div className="grid gap-4 rounded-xl border border-surface-2 bg-surface-1 p-4 sm:grid-cols-2">
        <Picker
          label="Model"
          hint={
            models.data
              ? `${installed.length} vision ${installed.length === 1 ? "model" : "models"} on disk`
              : "Reading the catalog…"
          }
          value={modelKey}
          onChange={setModelKey}
          options={installed.map((model) => ({
            value: model.key,
            label: `${model.display_name}${model.quantization ? ` · ${model.quantization}` : ""}`,
          }))}
          empty="No vision models on disk. Download one from the Models page."
        />
        <Picker
          label="Dataset"
          hint={selectedDataset ? `${selectedDataset.sample_count} samples` : "Reading datasets…"}
          value={datasetSlug}
          onChange={setDatasetSlug}
          options={(datasets.data?.datasets ?? []).map((set) => ({
            value: set.slug,
            label: `${set.name} · ${set.sample_count}`,
          }))}
          empty="No datasets on disk. Generate or import one first."
        />

        <div className="sm:col-span-2">
          {selectedModel?.fit && selectedModel.fit.verdict !== "green" && (
            <p
              className={`mb-3 rounded-lg px-3 py-2 text-xs ${
                selectedModel.fit.verdict === "red"
                  ? "bg-[var(--color-regress-soft)]/20 text-[var(--color-regress)]"
                  : "bg-[var(--color-neutral-soft)]/20 text-[var(--color-neutral)]"
              }`}
            >
              {selectedModel.fit.headline} — {selectedModel.fit.detail}
            </p>
          )}

          {busy && (
            <p className="mb-3 flex items-center gap-2 rounded-lg bg-surface-2 px-3 py-2 text-xs text-ink-2">
              <Loader2 size="0.875rem" className="animate-spin" />
              {runner.data?.detail || "A run is already in progress."}
              {runner.data?.run_id && (
                <button
                  onClick={() => onStarted(runner.data!.run_id!)}
                  className="text-[var(--color-accent)] hover:underline"
                >
                  Open its console →
                </button>
              )}
            </p>
          )}

          {start.error && (
            <p className="mb-3 rounded-lg bg-[var(--color-regress-soft)]/20 px-3 py-2 text-xs text-[var(--color-regress)]">
              {start.error instanceof ApiError
                ? `${start.error.message}${start.error.remedy ? ` — ${start.error.remedy}` : ""}`
                : "Could not start the run."}
            </p>
          )}

          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => start.mutate()}
              disabled={!ready}
              className="inline-flex items-center gap-2 rounded-lg bg-[var(--color-accent)] px-4 py-2 text-sm font-medium text-surface-0 transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {start.isPending ? (
                <Loader2 size="0.9375rem" className="animate-spin" />
              ) : (
                <Play size="0.9375rem" />
              )}
              Run
            </button>
          </div>

          <RunParametersPanel value={params} onChange={setParams} />
        </div>
      </div>

      <section className="space-y-2">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-medium text-ink-1">Recent runs</h2>
          {(runs.data?.runs.length ?? 0) > 0 && <ClearAllRuns />}
        </div>
        {runs.data && runs.data.runs.length === 0 && (
          <p className="rounded-xl border border-dashed border-surface-3 px-6 py-10 text-center text-sm text-ink-2">
            Nothing has run yet.
          </p>
        )}
        <div className="space-y-2">
          {runs.data?.runs.map((run) => (
            <RunRow key={run.id} run={run} onOpen={() => onStarted(run.id)} />
          ))}
        </div>
      </section>
    </div>
  );
}

/**
 * The run's decode parameters, editable.
 *
 * These are conditions, not app policy. VisionDiff compares models; it should not
 * quietly decide how much room they get to answer in. A model that needs four
 * thousand tokens to count triangles is expensive, and that is a result worth
 * recording — not something to hide behind a cap someone else chose.
 *
 * What VisionDiff does insist on is that the conditions are *fixed and stated*.
 * They feed the run fingerprint, so two runs at different settings are correctly
 * not interchangeable, and they appear in the report's provenance. Both sides of
 * a comparison must share them, which is why they belong to the run rather than
 * to the model — a candidate given a bigger budget than the baseline would not be
 * a comparison at all.
 *
 * Collapsed by default: the defaults are reproducible and fine for most work, and
 * a form that opens with four numeric fields invites fiddling with settings the
 * reader does not yet have a reason to change.
 */
/** LM Studio's accepted values, plus our `default` meaning "send nothing". */
const REASONING_EFFORTS: readonly ReasoningEffort[] = [
  "default",
  "none",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
];

function RunParametersPanel({
  value,
  onChange,
}: {
  value: RunParameters;
  onChange: (next: RunParameters) => void;
}) {
  const [open, setOpen] = useState(false);
  const modified = (Object.keys(value) as (keyof RunParameters)[]).filter(
    (key) => value[key] !== DEFAULT_RUN_PARAMETERS[key],
  );

  const set = (key: keyof RunParameters, raw: string) => {
    const parsed = Number(raw);
    if (Number.isFinite(parsed)) onChange({ ...value, [key]: parsed });
  };

  // The backend rejects this rather than clamping, because clamping would run the
  // comparison under conditions nobody chose and then fingerprint them as though
  // they had. Said here too, so the reason arrives before the request does.
  const budgetOverflows = value.max_tokens + PROMPT_HEADROOM_TOKENS > value.context_length;

  return (
    <div className="mt-3 rounded-lg border border-surface-2 bg-surface-0/40">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs text-ink-2 hover:text-ink-1"
      >
        <ChevronRight
          size="0.75rem"
          className={`transition-transform ${open ? "rotate-90" : ""}`}
        />
        <span className="font-medium">Parameters</span>
        <span className="tnum truncate text-ink-3">
          temp {value.temperature} · seed {value.seed} · max {value.max_tokens} tokens · ctx{" "}
          {value.context_length} · rp {value.repeat_penalty}
          {value.reasoning_effort !== "default" && ` · reasoning ${value.reasoning_effort}`}
        </span>
        {modified.length > 0 && (
          <span className="ml-auto shrink-0 rounded bg-[var(--color-accent-soft)]/40 px-1.5 py-0.5 text-[0.625rem] text-[var(--color-accent)]">
            {modified.length} changed
          </span>
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-surface-2 px-3 py-3">
          <div className="grid gap-3 sm:grid-cols-4">
            <NumberField
              label="Max tokens"
              hint="Generation budget per sample"
              value={value.max_tokens}
              min={1}
              max={32768}
              onChange={(raw) => set("max_tokens", raw)}
            />
            <NumberField
              label="Context"
              hint="Must hold the image, the prompt and the answer"
              value={value.context_length}
              min={512}
              max={1048576}
              onChange={(raw) => set("context_length", raw)}
            />
            <NumberField
              label="Temperature"
              hint="0 is deterministic"
              value={value.temperature}
              min={0}
              max={2}
              step={0.1}
              onChange={(raw) => set("temperature", raw)}
            />
            <NumberField
              label="Seed"
              hint="Fixed, so a re-run is a real re-run"
              value={value.seed}
              min={0}
              max={2147483647}
              onChange={(raw) => set("seed", raw)}
            />
          </div>

          {budgetOverflows && (
            <p className="rounded-md border border-[var(--color-regress)]/40 bg-[var(--color-regress-soft)]/20 px-2.5 py-2 text-[0.6875rem] leading-relaxed text-[var(--color-regress)]">
              A {value.max_tokens}-token budget does not fit in a {value.context_length}-token
              context. Generation stops when the whole conversation fills the window, prompt and
              image included, so the real budget would be smaller than the one shown — raise the
              context to at least {value.max_tokens + PROMPT_HEADROOM_TOKENS}, or lower the budget.
            </p>
          )}

          <div className="grid gap-3 sm:grid-cols-4">
            <NumberField
              label="Repeat penalty"
              hint="1.0 disables it — see below"
              value={value.repeat_penalty}
              min={1}
              max={2}
              step={0.05}
              onChange={(raw) => set("repeat_penalty", raw)}
            />
            <NumberField
              label="Top-k"
              hint="0 disables it"
              value={value.top_k}
              min={0}
              max={500}
              onChange={(raw) => set("top_k", raw)}
            />
            <NumberField
              label="Top-p"
              hint="1.0 disables it"
              value={value.top_p}
              min={0}
              max={1}
              step={0.01}
              onChange={(raw) => set("top_p", raw)}
            />
            <NumberField
              label="Min-p"
              hint="0 disables it"
              value={value.min_p}
              min={0}
              max={1}
              step={0.01}
              onChange={(raw) => set("min_p", raw)}
            />
          </div>

          <label className="block">
            <span className="text-[0.6875rem] font-medium text-ink-1">Reasoning effort</span>
            <select
              value={value.reasoning_effort}
              onChange={(event) =>
                onChange({ ...value, reasoning_effort: event.target.value as ReasoningEffort })
              }
              className="mt-1 w-full rounded-md border border-surface-2 bg-surface-0 px-2.5 py-1.5 text-sm text-ink-0 focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
            >
              {REASONING_EFFORTS.map((effort) => (
                <option key={effort} value={effort}>
                  {effort === "default" ? "default — leave it to the model" : effort}
                </option>
              ))}
            </select>
            <span className="mt-0.5 block text-[0.625rem] leading-tight text-ink-3">
              Most models honour only off/on, so anything above <code>none</code> means &ldquo;think
              first&rdquo;. Sent only when it is not <code>default</code>.
            </span>
          </label>

          <p className="text-[0.6875rem] leading-relaxed text-ink-3">
            <span className="text-ink-2">Every one of these is sent on every request</span>, even
            the ones set to do nothing — a decode parameter left out is not neutral, it is whatever
            your LM Studio happens to default to, and it would enter the result without being
            recorded. The repeat penalty defaults to 1.1 rather than 1.0 for a measured reason: with
            no penalty, greedy decoding let Gemma 4 26B A4B repeat itself for its entire 4000-token
            budget and answer nothing at all, where the same request with 1.1 answered in 239.
          </p>

          <p className="text-[0.6875rem] leading-relaxed text-ink-3">
            Both sides of a comparison run under these exact settings, and they are part of the
            run&apos;s fingerprint — so a run at a different budget is a different experiment rather
            than a contradictory result. Whatever a model spends within the budget is measured and
            reported; if it runs out before answering, that sample is marked{" "}
            <span className="text-[var(--color-neutral)]">cut off</span> rather than counted as a
            wrong answer.
          </p>

          {modified.length > 0 && (
            <button
              onClick={() => onChange(DEFAULT_RUN_PARAMETERS)}
              className="text-[0.6875rem] text-[var(--color-accent)] hover:underline"
            >
              Reset to defaults
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function NumberField({
  label,
  hint,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  hint: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (raw: string) => void;
}) {
  return (
    <label className="block">
      <span className="text-[0.6875rem] font-medium text-ink-1">{label}</span>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step ?? 1}
        onChange={(event) => onChange(event.target.value)}
        className="tnum mt-1 w-full rounded-md border border-surface-2 bg-surface-0 px-2.5 py-1.5 text-sm text-ink-0 focus:border-[var(--color-accent)] focus:outline-none"
      />
      <span className="mt-0.5 block text-[0.625rem] leading-tight text-ink-3">{hint}</span>
    </label>
  );
}

/**
 * One row in the recent-runs list, with its own delete control.
 *
 * A div rather than a button, because the delete control is a button and nesting
 * one inside another is invalid HTML — the browser un-nests it and the layout
 * quietly falls apart.
 *
 * Deletion confirms inline instead of in a modal. What is at stake is a row of
 * results that can be recomputed by pressing Run again, so a dialog would be
 * heavier than the decision. Deleting a *Model* opens a real dialog, because
 * that removes gigabytes from disk and cannot be undone by re-running anything.
 */
function RunRow({ run, onOpen }: { run: Run; onOpen: () => void }) {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const remove = useMutation({
    mutationFn: () => deleteRun(run.id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      setConfirming(false);
    },
  });

  const running = !TERMINAL_RUN_STATUSES.includes(run.status);

  return (
    <div className="relative overflow-hidden rounded-lg border border-surface-2 bg-surface-1 hover:bg-surface-2">
      {/* The whole row opens the run, not just its text.
          A stretched, absolutely-positioned button rather than one wrapping the
          content, because the row also holds a delete control and a button
          inside a button is invalid HTML — the browser un-nests it. The content
          layer is pointer-transparent so clicks fall through to this, and only
          the delete control opts back in. */}
      <button
        onClick={onOpen}
        aria-label={`Open run: ${run.model_display_name} over ${run.dataset_slug}`}
        className="absolute inset-0 cursor-pointer"
      />

      <div className="pointer-events-none relative flex items-center gap-3 px-4 py-3">
        <StatusIcon status={run.status} />
        <span className="min-w-0 flex-1 truncate text-left text-sm text-ink-1">
          {run.model_display_name}
          <span className="text-ink-3"> over </span>
          {run.dataset_slug}
          {run.run_seq > 1 && (
            <span
              className="text-ink-3"
              title={`Run ${run.run_seq} with this exact fingerprint — same model, dataset and settings as an earlier run. Re-runs never overwrite, so comparing them measures how much the model varies between identical runs.`}
            >
              {" "}
              · re-run #{run.run_seq}
            </span>
          )}
        </span>

        {run.status === "completed" && (
          <span
            className="tnum shrink-0 text-sm text-ink-2"
            title={`Mean score ${run.mean_score.toFixed(3)} across ${run.sample_count} samples, and ${formatDuration(run.total_wall_clock_ms)} of inference time. Model loading and the discarded warm-up are not counted in the time.`}
          >
            {run.mean_score.toFixed(3)} · {formatDuration(run.total_wall_clock_ms)}
          </span>
        )}
        {running && <RunRowProgress run={run} />}

        <span className="shrink-0 text-xs text-ink-3">
          {new Date(run.created_at).toLocaleString(undefined, {
            month: "short",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
          })}
        </span>

        {confirming ? (
          <span className="pointer-events-auto flex shrink-0 items-center gap-2">
            <span className="text-xs text-ink-2">Delete permanently?</span>
            <button
              onClick={() => remove.mutate()}
              disabled={remove.isPending}
              className="rounded-md bg-[var(--color-regress)] px-2.5 py-1 text-xs font-medium text-surface-0 hover:opacity-90 disabled:opacity-50"
            >
              Delete
            </button>
            <button
              onClick={() => setConfirming(false)}
              className="rounded-md bg-surface-2 px-2.5 py-1 text-xs text-ink-1 hover:bg-surface-3"
            >
              Cancel
            </button>
          </span>
        ) : (
          <button
            onClick={() => setConfirming(true)}
            disabled={running}
            title={running ? "Cancel the run before deleting it" : "Delete this run permanently"}
            className="pointer-events-auto shrink-0 rounded-md p-1.5 text-ink-3 hover:bg-surface-3 hover:text-[var(--color-regress)] disabled:cursor-not-allowed disabled:opacity-30 disabled:hover:bg-transparent disabled:hover:text-ink-3"
          >
            <Trash2 size="0.875rem" />
          </button>
        )}
      </div>

      {remove.error && (
        <p className="relative px-4 pb-2 text-xs text-[var(--color-regress)]">
          {remove.error instanceof ApiError ? remove.error.message : "Could not delete this run."}
        </p>
      )}
    </div>
  );
}

/** Clears every finished Run. Anything still executing is left alone. */
function ClearAllRuns() {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const clear = useMutation({
    mutationFn: deleteAllRuns,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      setConfirming(false);
    },
  });

  if (!confirming) {
    return (
      <button
        onClick={() => setConfirming(true)}
        className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-ink-3 hover:bg-surface-2 hover:text-[var(--color-regress)]"
      >
        <Trash2 size="0.75rem" />
        Clear all
      </button>
    );
  }

  return (
    <span className="flex items-center gap-2">
      <span className="text-xs text-ink-2">Delete every finished run?</span>
      <button
        onClick={() => clear.mutate()}
        disabled={clear.isPending}
        className="rounded-md bg-[var(--color-regress)] px-2.5 py-1 text-xs font-medium text-surface-0 hover:opacity-90 disabled:opacity-50"
      >
        Delete all
      </button>
      <button
        onClick={() => setConfirming(false)}
        className="rounded-md bg-surface-2 px-2.5 py-1 text-xs text-ink-1 hover:bg-surface-3"
      >
        Cancel
      </button>
    </span>
  );
}

/**
 * Delete control for the run detail header.
 *
 * Only rendered once the Run has finished — deleting the row out from under a
 * running executor would leave it writing Predictions against a Run that no
 * longer exists, so the backend refuses it and the UI does not offer it.
 */
function DeleteRunButton({ runId, onDeleted }: { runId: string; onDeleted: () => void }) {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const remove = useMutation({
    mutationFn: () => deleteRun(runId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      // Back to the list: the page we are standing on no longer has a subject.
      onDeleted();
    },
  });

  if (!confirming) {
    return (
      <button
        onClick={() => setConfirming(true)}
        className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3 hover:text-[var(--color-regress)]"
      >
        <Trash2 size="0.8125rem" />
        Delete
      </button>
    );
  }

  return (
    <span className="flex items-center gap-2">
      <span className="text-xs text-ink-2">Delete this run and its samples?</span>
      <button
        onClick={() => remove.mutate()}
        disabled={remove.isPending}
        className="rounded-md bg-[var(--color-regress)] px-3 py-1.5 text-sm font-medium text-surface-0 hover:opacity-90 disabled:opacity-50"
      >
        Delete
      </button>
      <button
        onClick={() => setConfirming(false)}
        className="rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3"
      >
        Cancel
      </button>
    </span>
  );
}

/** What a Run is doing before it reaches the first Sample. */
const PRE_INFERENCE_LABELS: Record<string, string> = {
  queued: "queued",
  preflight: "preflight",
  loading: "loading model",
  warming_up: "warming up",
};

/**
 * How far a running Run has got, shown in the list so you do not have to open it.
 *
 * The count comes from the prediction total rather than from the SSE stream: a
 * Prediction row is committed per Sample, so the count is already authoritative,
 * and one cheap query beats holding an EventSource open for every row in the
 * list.
 *
 * Mounted only for non-terminal Runs, so the polling stops by unmounting when the
 * row flips to completed.
 */
function RunRowProgress({ run }: { run: Run }) {
  const { data } = useQuery({
    queryKey: ["run-progress", run.id],
    // limit=1 because only the `total` is wanted; the page of rows is discarded.
    queryFn: () => getPredictions(run.id, { limit: 1 }),
    refetchInterval: 1500,
  });

  const done = data?.total ?? 0;
  const total = run.sample_count;

  // Before the first Sample lands, a count would read as a stall — loading a 26B
  // model takes far longer than answering any one Sample. Name the phase instead.
  if (done === 0 && run.status in PRE_INFERENCE_LABELS) {
    return (
      <span className="shrink-0 text-sm text-[var(--color-accent)]">
        {PRE_INFERENCE_LABELS[run.status]}…
      </span>
    );
  }

  const percent = total > 0 ? (done / total) * 100 : 0;

  return (
    <>
      <span className="tnum shrink-0 text-sm text-ink-1">
        {done} / {total}
        <span className="ml-1.5 text-ink-3">({percent.toFixed(0)}%)</span>
      </span>
      {/* Pinned to the row's bottom edge: the same information as the numbers,
          readable at a glance down a list without reading any of them. */}
      <span
        className="absolute inset-x-0 bottom-0 h-0.5 bg-[var(--color-accent)] transition-[width] duration-500"
        style={{ width: `${percent}%` }}
      />
    </>
  );
}

// --- one run ------------------------------------------------------------------

function RunDetail({ runId, onDeleted }: { runId: string; onDeleted: () => void }) {
  const queryClient = useQueryClient();
  const [live, setLive] = useState(true);

  const { data: run, error } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => getRun(runId),
    // While the run is going the console carries the detail; this only has to
    // catch the transition to a terminal state and the final scorecard.
    refetchInterval: live ? 4000 : false,
  });

  useEffect(() => {
    if (run && TERMINAL_RUN_STATUSES.includes(run.status)) setLive(false);
  }, [run]);

  const stop = useMutation({
    mutationFn: () => cancelRun(runId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["run", runId] }),
  });

  if (error) {
    return (
      <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-4 py-3 text-sm text-[var(--color-regress)]">
        {error instanceof ApiError ? error.message : "Could not load this run."}
      </p>
    );
  }
  if (!run) return <div className="h-64 animate-pulse rounded-xl bg-surface-1" />;

  const running = !TERMINAL_RUN_STATUSES.includes(run.status);

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <StatusIcon status={run.status} />
            <h1 className="truncate text-lg font-semibold text-ink-0">{run.model_display_name}</h1>
          </div>
          <p className="mt-0.5 text-sm text-ink-2">
            over{" "}
            <span className="font-mono text-xs">
              {run.dataset_slug}@{run.dataset_version}
            </span>{" "}
            · {run.sample_count} samples
            {run.run_seq > 1 && ` · re-run #${run.run_seq}`}
          </p>
        </div>

        {running ? (
          <button
            onClick={() => stop.mutate()}
            disabled={stop.isPending}
            className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3 disabled:opacity-50"
          >
            <Square size="0.8125rem" />
            Cancel
          </button>
        ) : (
          <DeleteRunButton runId={runId} onDeleted={onDeleted} />
        )}
      </header>

      {run.error_message && (
        <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-4 py-3 text-sm text-[var(--color-regress)]">
          {run.error_message}
        </p>
      )}

      <RunConsole
        runId={runId}
        onFinished={() => {
          queryClient.invalidateQueries({ queryKey: ["run", runId] });
          queryClient.invalidateQueries({ queryKey: ["runs"] });
          queryClient.invalidateQueries({ queryKey: ["hardware"] });
        }}
      />

      {run.status === "completed" && (
        <>
          <RunScorecard run={run} />
          <section className="space-y-2">
            <h2 className="text-sm font-medium text-ink-1">Samples</h2>
            <PredictionTable runId={runId} datasetSlug={run.dataset_slug} />
          </section>
        </>
      )}

      <details className="rounded-xl border border-surface-2 bg-surface-1 p-4">
        <summary className="cursor-pointer text-xs font-medium text-ink-1">Provenance</summary>
        <dl className="mt-3 grid gap-2 text-[0.6875rem] sm:grid-cols-2">
          <Provenance label="Fingerprint" value={run.fingerprint} mono />
          <Provenance
            label="Decode"
            value={`temp ${run.temperature} · seed ${run.seed} · max ${run.max_tokens} · ctx ${run.context_length}`}
          />
          {/* The four that used to come from whatever the local LM Studio defaulted
              to. Stated here because a result is only as reproducible as the
              conditions it can name. */}
          <Provenance
            label="Sampler"
            value={`top-k ${run.top_k} · top-p ${run.top_p} · min-p ${run.min_p} · repeat penalty ${run.repeat_penalty}`}
          />
          <Provenance
            label="Reasoning"
            value={
              run.reasoning_effort === "default"
                ? `model default${
                    run.environment.model_reasoning_default
                      ? ` (${String(run.environment.model_reasoning_default)})`
                      : ""
                  }`
                : run.reasoning_effort
            }
          />
          <Provenance
            label="Model"
            value={`${run.model_key}${run.model_quantization ? ` · ${run.model_quantization}` : ""}${run.model_params ? ` · ${run.model_params}` : ""}`}
            mono
          />
          <Provenance label="Started" value={run.started_at ?? "—"} />
          {Object.entries(run.environment)
            .filter(([key]) => key !== "scorers")
            .map(([key, value]) => (
              <Provenance key={key} label={key} value={String(value)} />
            ))}
        </dl>
      </details>
    </div>
  );
}

function Provenance({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-ink-3">{label}</dt>
      <dd className={`truncate text-ink-1 ${mono ? "font-mono" : ""}`} title={value}>
        {value}
      </dd>
    </div>
  );
}

function StatusIcon({ status }: { status: Run["status"] }) {
  if (status === "completed")
    return <CheckCircle2 size="0.9375rem" className="text-[var(--color-improve)]" />;
  if (status === "failed")
    return <XCircle size="0.9375rem" className="text-[var(--color-regress)]" />;
  if (status === "cancelled")
    return <CircleSlash size="0.9375rem" className="text-[var(--color-neutral)]" />;
  return <Loader2 size="0.9375rem" className="animate-spin text-[var(--color-accent)]" />;
}

function Picker({
  label,
  hint,
  value,
  onChange,
  options,
  empty,
}: {
  label: string;
  hint: string;
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string }[];
  empty: string;
}) {
  return (
    <label className="block">
      <span className="flex items-baseline justify-between">
        <span className="text-xs font-medium text-ink-1">{label}</span>
        <span className="text-[0.6875rem] text-ink-3">{hint}</span>
      </span>
      {options.length === 0 ? (
        <p className="mt-1.5 rounded-md border border-dashed border-surface-3 px-3 py-2 text-xs text-ink-3">
          {empty}
        </p>
      ) : (
        <select
          value={value}
          onChange={(event) => onChange(event.target.value)}
          className="mt-1.5 w-full rounded-md border border-surface-2 bg-surface-0 px-3 py-2 text-sm text-ink-0 focus:border-[var(--color-accent)] focus:outline-none"
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      )}
    </label>
  );
}

function BackLink({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="inline-flex items-center gap-[0.45rem] rounded-lg border border-surface-2 bg-surface-1 px-[0.9rem] py-[0.5rem] text-sm font-medium text-ink-1 transition-colors hover:border-surface-3 hover:bg-surface-2 hover:text-ink-0"
    >
      <ArrowLeft size="1.05rem" />
      {label}
    </button>
  );
}
