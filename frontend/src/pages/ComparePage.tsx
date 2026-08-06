import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  CircleSlash,
  GitCompare,
  Loader2,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  ApiError,
  cancelComparison,
  createComparison,
  DEFAULT_RUN_PARAMETERS,
  deleteAllComparisons,
  deleteComparison,
  getComparison,
  getComparisons,
  getDatasets,
  getModels,
  getRunnerState,
  getRuns,
  previewComparison,
  TERMINAL_COMPARISON_STATUSES,
  type Comparison,
  type ComparisonSideRequest,
  type ComparisonStatus,
  type HistoryKind,
  type Model,
  type Run,
  type RunParameters,
  type Transition,
} from "@/lib/api";
import { CachedComparisonBanner } from "@/components/CachedComparisonBanner";
import { ComparisonDurationCell, DatasetCell, ShortIdCell } from "@/components/ListCells";
import { RegressionMatrix } from "@/components/RegressionMatrix";
import { ReportExport } from "@/components/ReportExport";
import { SeeAllInHistory } from "@/components/SeeAllInHistory";
import { RunConsole } from "@/components/RunConsole";
import { RunParametersPanel } from "@/components/RunParametersPanel";
import { TransitionTable } from "@/components/TransitionTable";
import { VerdictBanner } from "@/components/VerdictBanner";
import { formatDuration } from "@/lib/format";

/**
 * Baseline against Candidate: the question the whole tool is built around.
 *
 * A comparison is two runs, diffed. Each side is either a model run here and now
 * — both executed back to back under one lock, so nothing changes the machine
 * between them — or a run that already finished, since a run *is* the
 * measurement and re-taking it to answer a question already on disk is waste.
 *
 * Both choices cost something, and the page says which. Running fresh costs
 * time. Reusing costs adjacency: two runs recorded weeks apart saw whatever the
 * machine was doing then, and outputs are not deterministic at temperature 0
 * even under an identical fingerprint. Likewise the conditions are shared by
 * default and may be set per side, because equal budgets are not automatically
 * the fairer test — a model that thinks before answering is cut off at a terse
 * model's budget and scores zero, which measures the budget. Every one of these
 * shows up beside the verdict rather than being decided silently.
 *
 * Which comparison is on screen lives in the URL (`#/compare/<id>`), so a refresh
 * mid-run returns to the console rather than to the form, and a finished report
 * is linkable.
 */
/**
 * How many comparisons the list below the form shows.
 *
 * Short on purpose, for the same reason as the Runs page's: this screen is for
 * setting up a comparison and watching it, and the archive is one nav item away
 * with search and paging already built. Two lists of the same rows is how they
 * end up disagreeing about what exists.
 */
const RECENT_COMPARISONS = 5;

export function ComparePage({
  section,
  onSectionChange,
  backLink,
  onOpenHistory,
}: {
  section: string;
  onSectionChange: (section: string) => void;
  /** Where to return to, when this comparison was opened from somewhere else. */
  backLink?: { label: string; onClick: () => void };
  onOpenHistory: (kind: HistoryKind) => void;
}) {
  return section ? (
    <div className="space-y-5">
      <BackLink
        label={backLink?.label ?? "All comparisons"}
        onClick={backLink?.onClick ?? (() => onSectionChange(""))}
      />
      <ComparisonDetail comparisonId={section} />
    </div>
  ) : (
    <NewComparison onStarted={onSectionChange} onOpenHistory={onOpenHistory} />
  );
}

// --- new comparison -----------------------------------------------------------

/** What a side is: a model to run now, or a run that already finished. */
type SideMode = "run" | "reuse";

interface SideState {
  mode: SideMode;
  modelKey: string;
  runId: string;
  /** Only used when `mode` is `run` and per-side parameters are switched on. */
  params: RunParameters;
}

const EMPTY_SIDE: SideState = {
  mode: "run",
  modelKey: "",
  runId: "",
  params: DEFAULT_RUN_PARAMETERS,
};

function NewComparison({
  onStarted,
  onOpenHistory,
}: {
  onStarted: (id: string) => void;
  onOpenHistory: (kind: HistoryKind) => void;
}) {
  const queryClient = useQueryClient();
  const [baseline, setBaseline] = useState<SideState>(EMPTY_SIDE);
  const [candidate, setCandidate] = useState<SideState>(EMPTY_SIDE);
  const [datasetSlug, setDatasetSlug] = useState("");
  const [shared, setShared] = useState<RunParameters>(DEFAULT_RUN_PARAMETERS);
  const [perSideParams, setPerSideParams] = useState(false);

  const models = useQuery({
    queryKey: ["models", true],
    queryFn: () => getModels({ visionOnly: true }),
  });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: getDatasets });
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => getRuns(200) });
  const comparisons = useQuery({
    queryKey: ["comparisons"],
    queryFn: () => getComparisons(RECENT_COMPARISONS),
    // Polls only while something is running, so an idle page is silent.
    refetchInterval: (query) =>
      query.state.data?.comparisons.some(
        (comparison) => !TERMINAL_COMPARISON_STATUSES.includes(comparison.status),
      )
        ? 2500
        : false,
  });
  const runner = useQuery({
    queryKey: ["runner-state"],
    queryFn: getRunnerState,
    refetchInterval: 3000,
  });

  const installed: Model[] = models.data?.installed ?? [];
  const finishedRuns = (runs.data?.runs ?? []).filter((run) => run.status === "completed");

  // Preselect two *different* models when there are two, because the common case
  // is comparing a pair rather than a model with itself.
  useEffect(() => {
    const list = models.data?.installed ?? [];
    if (!list.length) return;
    setBaseline((side) => (side.modelKey ? side : { ...side, modelKey: list[0].key }));
    setCandidate((side) =>
      side.modelKey ? side : { ...side, modelKey: (list[1] ?? list[0]).key },
    );
  }, [models.data]);
  useEffect(() => {
    const first = datasets.data?.datasets[0];
    if (!datasetSlug && first) setDatasetSlug(first.slug);
  }, [datasets.data, datasetSlug]);

  // A reused run fixes the dataset — it measured what it measured — so the
  // picker stops being a choice and becomes a statement.
  const reusedRun = (side: SideState) =>
    side.mode === "reuse" ? finishedRuns.find((run) => run.id === side.runId) : undefined;
  const anchorRun = reusedRun(baseline) ?? reusedRun(candidate);
  const effectiveDataset = anchorRun?.dataset_slug ?? datasetSlug;

  const bothReused = baseline.mode === "reuse" && candidate.mode === "reuse";

  const chosen = (side: SideState) => (side.mode === "reuse" ? side.runId : side.modelKey);
  const sameRun = bothReused && baseline.runId && baseline.runId === candidate.runId;
  const selectionReady = Boolean(chosen(baseline) && chosen(candidate) && effectiveDataset);

  // The exact body the button would send. Shared with the cache lookup so the
  // fingerprint previewed is the fingerprint that would be created — a preview
  // built from different fields would answer about a different experiment.
  const proposed = {
    dataset_slug: effectiveDataset,
    ...shared,
    baseline: sideRequest(baseline, perSideParams),
    candidate: sideRequest(candidate, perSideParams),
  };

  /**
   * Fingerprint the pending selection and look it up.
   *
   * Keyed on the request body, so it re-runs when any option changes and is
   * served from cache when one changes back. Errors are swallowed on purpose:
   * this is an optional convenience, and a model that cannot be resolved will
   * produce a real, actionable error on the Compare button a moment later.
   */
  const preview = useQuery({
    queryKey: ["comparison-preview", JSON.stringify(proposed)],
    queryFn: () => previewComparison(proposed),
    enabled: selectionReady && !sameRun,
    retry: false,
    // A fingerprint is a pure function of the selection, so a repeat lookup for
    // an unchanged form is waste. Not `Infinity`: a comparison finished in
    // another tab should start showing up here without a reload.
    staleTime: 30_000,
  });

  const start = useMutation({
    mutationFn: () => createComparison(proposed),
    onSuccess: (comparison) => {
      // Without this the list still holds its pre-creation copy, and coming back
      // from the report shows a stale page until a background refetch lands —
      // which, while the executor is committing a prediction per sample against
      // the same database, took seconds and read as the comparison being lost.
      queryClient.invalidateQueries({ queryKey: ["comparisons"] });
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      onStarted(comparison.id);
    },
  });

  const selectedDataset = datasets.data?.datasets.find((set) => set.slug === effectiveDataset);
  const busy = runner.data?.busy ?? false;
  const sameModel =
    baseline.mode === "run" &&
    candidate.mode === "run" &&
    Boolean(baseline.modelKey) &&
    baseline.modelKey === candidate.modelKey;

  const ready =
    selectionReady &&
    !sameRun &&
    // Two finished runs need no GPU at all, so a busy runner is no obstacle.
    (bothReused || !busy) &&
    !start.isPending;

  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-lg font-semibold text-ink-0">Compare</h1>
        <p className="mt-0.5 max-w-3xl text-sm text-ink-2">
          Two models over the same dataset, run one after the other on a card neither has to share.
          Either side can instead be a run you already have — a finished run is the measurement, and
          re-taking it to answer a question already on disk is waste. The result is a verdict with a
          confidence interval, not an impression.
        </p>
      </header>

      <div className="space-y-4 rounded-xl border border-surface-2 bg-surface-1 p-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <SidePicker
            label="Baseline"
            hint="The reference"
            side={baseline}
            onChange={setBaseline}
            models={installed}
            runs={eligibleRuns(finishedRuns, reusedRun(candidate), candidate.runId)}
          />
          <SidePicker
            label="Candidate"
            hint="The one under evaluation"
            side={candidate}
            onChange={setCandidate}
            models={installed}
            runs={eligibleRuns(finishedRuns, reusedRun(baseline), baseline.runId)}
          />
        </div>

        {anchorRun ? (
          <p className="rounded-lg bg-surface-2 px-3 py-2 text-xs text-ink-2">
            Dataset: <span className="font-mono text-ink-1">{anchorRun.dataset_slug}</span> ·{" "}
            {anchorRun.sample_count} samples — fixed by the run you selected, which measured that
            dataset and no other.
          </p>
        ) : (
          <Picker
            label="Dataset"
            hint={
              selectedDataset
                ? `${selectedDataset.sample_count} samples, each answered twice`
                : "Reading datasets…"
            }
            value={datasetSlug}
            onChange={setDatasetSlug}
            options={(datasets.data?.datasets ?? []).map((set) => ({
              value: set.slug,
              label: `${set.name} · ${set.sample_count}`,
            }))}
            empty="No datasets on disk. Generate or import one first."
          />
        )}

        {sameModel && (
          // Allowed on purpose, and worth explaining rather than blocking: it
          // is the only way to measure a model's own run-to-run variance.
          <p className="rounded-lg bg-surface-2 px-3 py-2 text-xs leading-relaxed text-ink-2">
            <span className="text-ink-1">The same model on both sides.</span> This is a
            self-consistency check rather than a mistake: identical settings do not guarantee
            identical answers, so running a model against itself measures how much it varies on its
            own. Any verdict resting on a delta smaller than that is not a finding — which is worth
            knowing before trusting a close result between two different models.
          </p>
        )}

        {sameRun && (
          <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-3 py-2 text-xs leading-relaxed text-[var(--color-regress)]">
            Both sides point at the same run. It agrees with itself on every sample by construction,
            so the delta would be exactly zero having measured nothing. To check a model&apos;s own
            variance, compare two <em>separate</em> runs of it.
          </p>
        )}

        {bothReused && !sameRun && (
          <p className="rounded-lg bg-surface-2 px-3 py-2 text-xs leading-relaxed text-ink-2">
            <span className="text-ink-1">Both sides are finished runs</span>, so nothing needs the
            GPU and the verdict lands immediately. They were not measured back to back, though —
            whatever the machine was doing when each ran is baked into its numbers, and the report
            says so beside the verdict.
          </p>
        )}

        {busy && !bothReused && (
          <p className="flex items-center gap-2 rounded-lg bg-surface-2 px-3 py-2 text-xs text-ink-2">
            <Loader2 size="0.875rem" className="animate-spin" />
            {runner.data?.detail || "A run is already in progress."}
          </p>
        )}

        {start.error && (
          <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-3 py-2 text-xs text-[var(--color-regress)]">
            {start.error instanceof ApiError
              ? `${start.error.message}${start.error.remedy ? ` — ${start.error.remedy}` : ""}`
              : "Could not start the comparison."}
          </p>
        )}

        {/* Above the button, not below it: a result already on disk is only
            useful if it is offered before the twenty minutes are spent. */}
        {preview.data && preview.data.cached.length > 0 && (
          <CachedComparisonBanner preview={preview.data} onOpen={onStarted} />
        )}

        <button
          onClick={() => start.mutate()}
          disabled={!ready}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--color-accent)] px-4 py-2 text-sm font-medium text-surface-0 transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {start.isPending ? (
            <Loader2 size="0.9375rem" className="animate-spin" />
          ) : (
            <GitCompare size="0.9375rem" />
          )}
          Compare
        </button>

        {!bothReused && (
          <ConditionsSection
            baseline={baseline}
            candidate={candidate}
            shared={shared}
            onSharedChange={setShared}
            onSideChange={{ baseline: setBaseline, candidate: setCandidate }}
            perSide={perSideParams}
            onPerSideChange={setPerSideParams}
          />
        )}

        <p className="text-[0.6875rem] leading-relaxed text-ink-3">
          Each side that has to be run is loaded, measured and unloaded before the next one starts,
          and the GPU is held across both — releasing it between them would let something else
          change the machine the second half is measured on. Expect roughly twice the wall clock of
          a single run for each side that is not already done.
        </p>
      </div>

      <section className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-medium text-ink-1">Recent comparisons</h2>
          <div className="flex items-center gap-1">
            <SeeAllInHistory
              total={comparisons.data?.total ?? 0}
              shown={RECENT_COMPARISONS}
              kind="comparison"
              onOpen={onOpenHistory}
            />
            {(comparisons.data?.comparisons.length ?? 0) > 0 && <ClearAllComparisons />}
          </div>
        </div>
        {comparisons.data && comparisons.data.comparisons.length === 0 && (
          <p className="rounded-xl border border-dashed border-surface-3 px-6 py-10 text-center text-sm text-ink-2">
            Nothing has been compared yet.
          </p>
        )}
        <div className="space-y-2">
          {comparisons.data?.comparisons.map((comparison) => (
            <ComparisonRow
              key={comparison.id}
              comparison={comparison}
              onOpen={() => onStarted(comparison.id)}
            />
          ))}
        </div>
      </section>
    </div>
  );
}

/** The request shape for one side. Conditions are only meaningful for a new run. */
function sideRequest(side: SideState, perSideParams: boolean): ComparisonSideRequest {
  if (side.mode === "reuse") return { run_id: side.runId };
  return {
    model_key: side.modelKey,
    conditions: perSideParams ? side.params : undefined,
  };
}

/**
 * Runs the other side has not already taken, over a dataset that can be paired.
 *
 * Filtering here rather than letting the backend reject it: an option that
 * cannot work should not be offered, and "those two runs measured different
 * datasets" is a better error to never see than to read.
 */
function eligibleRuns(runs: Run[], otherReused: Run | undefined, otherRunId: string): Run[] {
  return runs.filter(
    (run) =>
      run.id !== otherRunId && (!otherReused || run.dataset_slug === otherReused.dataset_slug),
  );
}

function modelOption(model: Model) {
  return {
    value: model.key,
    label: `${model.display_name}${model.quantization ? ` · ${model.quantization}` : ""}`,
  };
}

/** One side of the form: choose to run a model, or to reuse a finished run. */
function SidePicker({
  label,
  hint,
  side,
  onChange,
  models,
  runs,
}: {
  label: string;
  hint: string;
  side: SideState;
  onChange: (next: SideState) => void;
  models: Model[];
  runs: Run[];
}) {
  return (
    <div>
      <span className="flex items-baseline justify-between">
        <span className="text-xs font-medium text-ink-1">{label}</span>
        <span className="text-[0.6875rem] text-ink-3">{hint}</span>
      </span>

      <div className="mt-1.5 flex gap-1">
        {(
          [
            ["run", "Run now"],
            ["reuse", "Use a finished run"],
          ] as const
        ).map(([mode, text]) => (
          <button
            key={mode}
            onClick={() => onChange({ ...side, mode })}
            disabled={mode === "reuse" && runs.length === 0}
            title={
              mode === "reuse" && runs.length === 0
                ? "No finished run is available for this side yet."
                : undefined
            }
            className={`rounded-md px-2.5 py-1 text-xs transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              side.mode === mode
                ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                : "bg-surface-2 text-ink-2 hover:bg-surface-3"
            }`}
          >
            {text}
          </button>
        ))}
      </div>

      {side.mode === "run" ? (
        models.length === 0 ? (
          <p className="mt-1.5 rounded-md border border-dashed border-surface-3 px-3 py-2 text-xs text-ink-3">
            No vision models on disk. Download one from the Models page.
          </p>
        ) : (
          <select
            value={side.modelKey}
            onChange={(event) => onChange({ ...side, modelKey: event.target.value })}
            className="mt-1.5 w-full rounded-md border border-surface-2 bg-surface-0 px-3 py-2 text-sm text-ink-0 focus:border-[var(--color-accent)] focus:outline-none"
          >
            {models.map(modelOption).map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        )
      ) : (
        <select
          value={side.runId}
          onChange={(event) => onChange({ ...side, runId: event.target.value })}
          className="mt-1.5 w-full rounded-md border border-surface-2 bg-surface-0 px-3 py-2 text-sm text-ink-0 focus:border-[var(--color-accent)] focus:outline-none"
        >
          <option value="">Pick a finished run…</option>
          {runs.map((run) => (
            <option key={run.id} value={run.id}>
              {runLabel(run)}
            </option>
          ))}
        </select>
      )}
    </div>
  );
}

/**
 * Enough to tell two runs of the same model apart.
 *
 * The short id leads, because it is the only part guaranteed to differ: a model
 * re-run four times over one dataset in an afternoon produces four options
 * identical in name, dataset, date and often score. `run_seq` was here first and
 * did not solve it — it counts runs sharing a *fingerprint*, so two runs at
 * different settings are both `#1`. The same id is on the Runs list, so a run
 * picked here can be checked there.
 */
function runLabel(run: Run): string {
  const when = new Date(run.created_at).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  return `${run.short_id} · ${run.model_display_name} · ${run.dataset_slug} · ${run.mean_score.toFixed(3)} · ${when}`;
}

/**
 * The decode conditions for whichever sides are being run now.
 *
 * Shared by default, because the cleanest comparison holds everything but the
 * model constant. Per-side is offered rather than forbidden because forcing them
 * equal is not automatically the fairer test: a reasoning model held to a terse
 * model's token budget is cut off before it answers and scores zero, which
 * measures the budget rather than the model. Both directions are a kind of
 * unfairness, so the tool records what each side got and says so on the verdict
 * instead of choosing for you.
 */
function ConditionsSection({
  baseline,
  candidate,
  shared,
  onSharedChange,
  onSideChange,
  perSide,
  onPerSideChange,
}: {
  baseline: SideState;
  candidate: SideState;
  shared: RunParameters;
  onSharedChange: (next: RunParameters) => void;
  onSideChange: {
    baseline: (next: SideState) => void;
    candidate: (next: SideState) => void;
  };
  perSide: boolean;
  onPerSideChange: (next: boolean) => void;
}) {
  const running = (
    [
      ["baseline", baseline, onSideChange.baseline],
      ["candidate", candidate, onSideChange.candidate],
    ] as const
  ).filter(([, side]) => side.mode === "run");

  return (
    <div className="space-y-2">
      <label className="flex items-start gap-2 text-xs text-ink-2">
        <input
          type="checkbox"
          checked={perSide}
          onChange={(event) => onPerSideChange(event.target.checked)}
          className="mt-0.5 accent-[var(--color-accent)]"
        />
        <span>
          Give each side its own parameters
          <span className="mt-0.5 block text-[0.625rem] leading-relaxed text-ink-3">
            Off, both sides decode identically, which is the cleanest comparison. Turn it on when
            equal settings would themselves be unfair — a reasoning model held to a terse
            model&apos;s token budget is cut off before it answers and scores zero, which measures
            the budget rather than the model. Any difference is recorded and shown on the verdict.
          </span>
        </span>
      </label>

      {perSide ? (
        running.map(([role, side, setSide]) => (
          <div key={role}>
            <p className="text-[0.6875rem] font-medium text-ink-1 capitalize">{role}</p>
            <RunParametersPanel
              value={side.params}
              onChange={(next) => setSide({ ...side, params: next })}
              scope="run"
            />
          </div>
        ))
      ) : (
        <RunParametersPanel value={shared} onChange={onSharedChange} scope="comparison" />
      )}
    </div>
  );
}

// --- the list -----------------------------------------------------------------

const VERDICT_STYLES = {
  improvement: { label: "IMPROVEMENT", className: "text-[var(--color-improve)]" },
  regression: { label: "REGRESSION", className: "text-[var(--color-regress)]" },
  no_change: { label: "NO CHANGE", className: "text-[var(--color-neutral)]" },
} as const;

/**
 * The column tracks every comparison row shares.
 *
 * Fixed lengths for the same reason as a run row's — each row is its own grid,
 * so an `auto` track would size to that row alone. The verdict track is wide
 * enough for the longest phase label (`running candidate…`) as well as
 * `IMPROVEMENT +0.225`, because a row switches between them as it executes and
 * the columns should not move underneath a reader watching it.
 *
 * Status · id · models · dataset · duration · verdict · date · delete, matching
 * the runs list track for track where the two hold the same thing. The short id
 * and the dataset used to share the models cell, which put both at a different x
 * on every row depending on how long the two model names were.
 */
const ROW_GRID =
  "grid grid-cols-[1.25rem_5rem_minmax(0,1fr)_11.5rem_8.5rem_11rem_7.25rem_2rem] items-center";

/**
 * One row in the recent-comparisons list, with its own delete control.
 *
 * Structured exactly like a run's row, deliberately: a stretched, absolutely
 * positioned button covering the row, with a pointer-transparent content layer
 * above it and only the delete control opting back in. A button wrapping the
 * content would nest a button inside a button, which is invalid HTML and which
 * the browser silently un-nests.
 *
 * Deletion lives here rather than inside the report, so it works the same way in
 * both lists. Inline confirmation rather than a dialog, for the same reason it is
 * inline for a run: what is at stake is a conclusion that can be recomputed, and
 * the runs behind it are kept either way.
 */
function ComparisonRow({ comparison, onOpen }: { comparison: Comparison; onOpen: () => void }) {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const running = !TERMINAL_COMPARISON_STATUSES.includes(comparison.status);
  const verdict = comparison.verdict ? VERDICT_STYLES[comparison.verdict] : null;

  const remove = useMutation({
    mutationFn: () => deleteComparison(comparison.id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["comparisons"] });
      // The runs survive, but their "in N comparisons" count just changed.
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      setConfirming(false);
    },
  });

  return (
    <div className="relative overflow-hidden rounded-lg border border-surface-2 bg-surface-1 hover:bg-surface-2">
      {!confirming && (
        <button
          onClick={onOpen}
          aria-label={`Open comparison: ${comparison.baseline?.model_display_name ?? "?"} against ${
            comparison.candidate?.model_display_name ?? "?"
          } over ${comparison.dataset_slug}`}
          className="absolute inset-0 cursor-pointer"
        />
      )}

      {confirming ? (
        <div className="relative flex flex-wrap items-center justify-end gap-2 px-4 py-3">
          <span className="mr-auto text-xs text-ink-2">
            Delete this comparison? Both of its runs are kept.
          </span>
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
        </div>
      ) : (
        <div className={`pointer-events-none relative gap-3 px-4 py-3 ${ROW_GRID}`}>
          <ComparisonStatusIcon status={comparison.status} />
          <ShortIdCell value={comparison.short_id} title={comparison.id} />
          <span className="min-w-0 truncate text-sm text-ink-1">
            {comparison.baseline?.model_display_name ?? "—"}
            <span className="text-ink-3"> vs </span>
            {comparison.candidate?.model_display_name ?? "—"}
          </span>
          <DatasetCell slug={comparison.dataset_slug} />
          {/* Both sides, in the order they ran. One figure would have to be
              their sum, which hides that one model took four times the other. */}
          <ComparisonDurationCell comparison={comparison} />

          {/* One track whether it holds a verdict or a phase, so the date and
              the trash sit on the same edge while a comparison is still going. */}
          <span className="justify-self-end text-xs whitespace-nowrap">
            {verdict ? (
              <span className={`font-medium ${verdict.className}`}>
                {verdict.label}
                <span className="tnum ml-2 text-ink-2">
                  {comparison.score_delta >= 0 ? "+" : ""}
                  {comparison.score_delta.toFixed(3)}
                </span>
              </span>
            ) : (
              <span className="text-ink-3">{STATUS_LABELS[comparison.status]}</span>
            )}
          </span>

          <span className="justify-self-end text-xs whitespace-nowrap text-ink-3">
            {new Date(comparison.created_at).toLocaleString(undefined, {
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
            })}
          </span>

          <button
            onClick={() => setConfirming(true)}
            disabled={running}
            title={
              running
                ? "Cancel the comparison before deleting it"
                : "Delete this comparison. Both of its runs are kept."
            }
            className="pointer-events-auto justify-self-end rounded-md p-1.5 text-ink-3 hover:bg-surface-3 hover:text-[var(--color-regress)] disabled:cursor-not-allowed disabled:opacity-30 disabled:hover:bg-transparent disabled:hover:text-ink-3"
          >
            <Trash2 size="0.875rem" />
          </button>
        </div>
      )}

      {remove.error && (
        <p className="relative px-4 pb-2 text-xs text-[var(--color-regress)]">
          {remove.error instanceof ApiError
            ? remove.error.message
            : "Could not delete this comparison."}
        </p>
      )}
    </div>
  );
}

/**
 * Clears every finished Comparison. Every run is kept.
 *
 * The counterpart of "clear all runs", and safe for the same reason deleting one
 * comparison is: a verdict is a conclusion, cheap to recompute from runs that
 * stay exactly where they were. So there is no equivalent of the runs list's
 * "kept because something uses it" — nothing depends on a comparison.
 */
function ClearAllComparisons() {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const clear = useMutation({
    mutationFn: deleteAllComparisons,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["comparisons"] });
      // Every run's "in N comparisons" count just changed.
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      queryClient.invalidateQueries({ queryKey: ["history"] });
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
      <span
        className="text-xs text-ink-2"
        title="Only the verdicts and their transitions go. Both runs behind every one of them are kept, on the Runs page, ready to be compared again — recomputing a conclusion costs milliseconds, re-measuring it costs the GPU."
      >
        Delete every finished comparison? All runs are kept.
      </span>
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
      {clear.error && (
        <span className="text-xs text-[var(--color-regress)]">
          {clear.error instanceof ApiError ? clear.error.message : "Could not clear."}
        </span>
      )}
    </span>
  );
}

const STATUS_LABELS: Record<ComparisonStatus, string> = {
  queued: "queued",
  running_baseline: "running baseline…",
  running_candidate: "running candidate…",
  diffing: "diffing…",
  completed: "completed",
  failed: "failed",
  cancelled: "cancelled",
};

function ComparisonStatusIcon({ status }: { status: ComparisonStatus }) {
  if (status === "completed")
    return <CheckCircle2 size="0.9375rem" className="text-[var(--color-improve)]" />;
  if (status === "failed")
    return <XCircle size="0.9375rem" className="text-[var(--color-regress)]" />;
  if (status === "cancelled")
    return <CircleSlash size="0.9375rem" className="text-[var(--color-neutral)]" />;
  return <Loader2 size="0.9375rem" className="animate-spin text-[var(--color-accent)]" />;
}

// --- one comparison -----------------------------------------------------------

/**
 * The phases a Comparison moves through. Two runs and the arithmetic.
 *
 * Polled rather than streamed, unlike a run's console. A comparison changes state
 * four times over several minutes; the second-by-second detail lives in the
 * active run's console below, which is a real SSE stream.
 */
const PHASES: { key: ComparisonStatus; label: string; help: string }[] = [
  {
    key: "running_baseline",
    label: "Baseline",
    help: "The reference model runs the whole dataset. If it does not finish, no candidate is loaded and no verdict is computed — a verdict over a partial run would be a confident claim about a dataset that was never finished.",
  },
  {
    key: "running_candidate",
    label: "Candidate",
    help: "The same dataset on the same card, which was held throughout rather than released between the two, so nothing could change the machine in between.",
  },
  {
    key: "diffing",
    label: "Diff",
    help: "Pairs the two runs' answers by sample, classifies each into the regression matrix, and bootstraps a confidence interval on the paired score difference.",
  },
];

/**
 * One comparison's report.
 *
 * Read-only apart from Cancel, which acts on the thing being watched. Deletion
 * lives on the row in the list — the same place, and the same trash icon, as a
 * run's — so removing a result never sits inside the result.
 */
function ComparisonDetail({ comparisonId }: { comparisonId: string }) {
  const queryClient = useQueryClient();
  const [live, setLive] = useState(true);
  const [transition, setTransition] = useState<Transition | "">("");

  const { data: comparison, error } = useQuery({
    queryKey: ["comparison", comparisonId],
    queryFn: () => getComparison(comparisonId),
    refetchInterval: live ? 2500 : false,
  });

  useEffect(() => {
    if (!comparison || !TERMINAL_COMPARISON_STATUSES.includes(comparison.status)) return;
    setLive(false);
    // The list still holds this comparison mid-flight. Refreshing it here means
    // going back shows the verdict rather than "running candidate…" until a
    // background refetch catches up.
    queryClient.invalidateQueries({ queryKey: ["comparisons"] });
    queryClient.invalidateQueries({ queryKey: ["runs"] });
  }, [comparison, queryClient]);

  const stop = useMutation({
    mutationFn: () => cancelComparison(comparisonId),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["comparison", comparisonId] }),
  });

  if (error) {
    return (
      <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-4 py-3 text-sm text-[var(--color-regress)]">
        {error instanceof ApiError ? error.message : "Could not load this comparison."}
      </p>
    );
  }
  if (!comparison) return <div className="h-64 animate-pulse rounded-xl bg-surface-1" />;

  const running = !TERMINAL_COMPARISON_STATUSES.includes(comparison.status);
  const activeRun =
    comparison.status === "running_candidate" ? comparison.candidate : comparison.baseline;
  const baselineName = comparison.baseline?.model_display_name ?? "Baseline";
  const candidateName = comparison.candidate?.model_display_name ?? "Candidate";

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <ComparisonStatusIcon status={comparison.status} />
            <h1 className="truncate text-lg font-semibold text-ink-0">{baselineName}</h1>
            <ArrowRight size="0.9375rem" className="text-ink-3" />
            <h1 className="truncate text-lg font-semibold text-ink-0">{candidateName}</h1>
          </div>
          <p className="mt-0.5 text-sm text-ink-2">
            over{" "}
            <span className="font-mono text-xs">
              {comparison.dataset_slug}@{comparison.dataset_version}
            </span>{" "}
            · {comparison.sample_count} samples
            {comparison.run_seq > 1 && ` · re-run #${comparison.run_seq}`}
          </p>
        </div>

        {/* Cancel belongs here — it acts on the thing you are watching. Delete
            does not: it lives on the row in the list, so removing a comparison
            works the same way as removing a run and never sits next to the
            report it would destroy. */}
        {running && (
          <button
            onClick={() => stop.mutate()}
            disabled={stop.isPending}
            className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3 disabled:opacity-50"
          >
            <Square size="0.8125rem" />
            Cancel
          </button>
        )}
      </header>

      {comparison.error_message && (
        <p className="rounded-lg bg-[var(--color-regress-soft)]/20 px-4 py-3 text-sm leading-relaxed text-[var(--color-regress)]">
          {comparison.error_message}
        </p>
      )}

      <PhaseStrip comparison={comparison} />

      {activeRun && running && (
        <section className="space-y-2">
          <h2 className="text-sm font-medium text-ink-1">
            {comparison.status === "running_candidate" ? "Candidate" : "Baseline"} console
          </h2>
          <RunConsole
            key={activeRun.id}
            runId={activeRun.id}
            onFinished={() => {
              queryClient.invalidateQueries({ queryKey: ["comparison", comparisonId] });
              queryClient.invalidateQueries({ queryKey: ["hardware"] });
            }}
          />
        </section>
      )}

      {comparison.status === "completed" && (
        <>
          <VerdictBanner comparison={comparison} />
          <RegressionMatrix
            matrix={comparison.matrix}
            baselineName={baselineName}
            candidateName={candidateName}
            selected={transition}
            onSelect={setTransition}
          />
          <SideBySide comparison={comparison} />
          {/* Above the sample list rather than below it: 120 samples is a long
              scroll, and a control someone has to reach the bottom to find is a
              control most people never find. */}
          <ReportExport comparison={comparison} />
          <section className="space-y-2">
            <h2 className="text-sm font-medium text-ink-1">Samples</h2>
            <TransitionTable
              comparisonId={comparisonId}
              datasetSlug={comparison.dataset_slug}
              baselineName={baselineName}
              candidateName={candidateName}
              transition={transition}
              onTransitionChange={setTransition}
            />
          </section>
        </>
      )}

      <Provenance comparison={comparison} />
    </div>
  );
}

function PhaseStrip({ comparison }: { comparison: Comparison }) {
  const status = comparison.status;
  const order = PHASES.map((phase) => phase.key);
  const current = order.indexOf(status);
  const finished = status === "completed";

  // A reused side is never executed, so its phase is neither pending nor
  // running. Showing it as a step that will happen would be a promise the
  // comparison has no intention of keeping.
  const skipped: Partial<Record<ComparisonStatus, boolean>> = {
    running_baseline: comparison.baseline_reused,
    running_candidate: comparison.candidate_reused,
  };

  return (
    <ol className="flex flex-wrap items-center gap-x-1.5 gap-y-2 text-xs">
      {PHASES.map((phase, index) => {
        const isSkipped = Boolean(skipped[phase.key]);
        const state = isSkipped
          ? "skipped"
          : finished || (current >= 0 && index < current)
            ? "done"
            : index === current
              ? "active"
              : "pending";
        return (
          <li key={phase.key} className="flex items-center gap-1.5">
            <span
              title={
                isSkipped
                  ? `${phase.label} — skipped: this side is a run that had already finished, so nothing was re-measured.`
                  : `${phase.label} — ${phase.help}`
              }
              className={`inline-flex cursor-help items-center gap-1.5 rounded-md px-2 py-1 ${
                state === "active"
                  ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                  : state === "done"
                    ? "text-[var(--color-improve)]"
                    : "text-ink-3"
              }`}
            >
              {state === "active" ? (
                <Loader2 size="0.75rem" className="animate-spin" />
              ) : state === "done" ? (
                <CheckCircle2 size="0.75rem" />
              ) : (
                <span className="size-1.5 rounded-full bg-current opacity-40" />
              )}
              <span className={state === "skipped" ? "line-through" : undefined}>
                {phase.label}
              </span>
              {state === "skipped" && <span className="text-[0.625rem]">reused</span>}
            </span>
            {index < PHASES.length - 1 && <span className="text-ink-3">›</span>}
          </li>
        );
      })}
    </ol>
  );
}

/**
 * The two scorecards beside each other, with the difference in its own column.
 *
 * The delta column is the reason this is not two separate scorecards: reading
 * "3.4 s" against "0.9 s" and doing the subtraction in your head is exactly the
 * work a comparison should have already done. Accuracy is not the only axis — a
 * model that matches another's score for a tenth of the tokens is better on a
 * dimension the mean score cannot show.
 */
function SideBySide({ comparison }: { comparison: Comparison }) {
  const { baseline, candidate } = comparison;
  if (!baseline || !candidate) return null;

  const rows: {
    label: string;
    help: string;
    baseline: number;
    candidate: number;
    format: (value: number) => string;
    /**
     * How to render the difference, when the cell format would read wrongly for
     * it. "34 / 120" is the right way to show a pass count and "+18 / 120" is
     * not — the denominator is not what changed.
     */
    formatDelta?: (value: number) => string;
    /** Whether a larger number is the better one, for the delta's colour. */
    higherIsBetter: boolean | null;
  }[] = [
    {
      label: "Mean score",
      help: "Average scorer output across every sample, 0 to 1. Errored and cut-off samples count as zero and are included.",
      baseline: baseline.mean_score,
      candidate: candidate.mean_score,
      format: (value) => value.toFixed(3),
      higherIsBetter: true,
    },
    {
      label: "Passed",
      help: "Samples whose score cleared the scorer's pass threshold. The pass/fail projection the regression matrix is built from.",
      baseline: baseline.pass_count,
      candidate: candidate.pass_count,
      format: (value) => `${value} / ${baseline.pass_count + baseline.fail_count}`,
      formatDelta: (value) => `${value} samples`,
      higherIsBetter: true,
    },
    {
      label: "Mean latency",
      help: "Wall clock per sample, from sending the image to the last token. Errored samples excluded.",
      baseline: baseline.mean_latency_ms,
      candidate: candidate.mean_latency_ms,
      format: (value) => `${Math.round(value)} ms`,
      higherIsBetter: false,
    },
    {
      label: "Time to first token",
      help: "Mostly the cost of the vision encoder reading the image, which is what separates a heavy image tower from a slow decoder.",
      baseline: baseline.mean_ttft_ms,
      candidate: candidate.mean_ttft_ms,
      format: (value) => `${Math.round(value)} ms`,
      higherIsBetter: false,
    },
    {
      label: "Tokens per answer",
      help: "Completion tokens per sample, reasoning included. What the model spent to reach an answer.",
      baseline: baseline.scorecard.mean_tokens_out ?? 0,
      candidate: candidate.scorecard.mean_tokens_out ?? 0,
      format: (value) => String(Math.round(value)),
      higherIsBetter: false,
    },
    {
      label: "Reasoning tokens",
      help: "Tokens emitted on the private reasoning channel before answering. Only reasoning models produce these.",
      baseline: baseline.scorecard.mean_reasoning_tokens ?? 0,
      candidate: candidate.scorecard.mean_reasoning_tokens ?? 0,
      format: (value) => String(Math.round(value)),
      higherIsBetter: false,
    },
    {
      label: "Cut off",
      help: "Samples that hit the token limit before the model answered. They score zero without being wrong answers, so a lopsided count here undermines the score comparison.",
      baseline: baseline.scorecard.truncated_count ?? 0,
      candidate: candidate.scorecard.truncated_count ?? 0,
      format: (value) => String(value),
      higherIsBetter: false,
    },
    {
      label: "Wall clock",
      help: "Total request time across the whole dataset. Excludes model load and the discarded warm-up.",
      baseline: baseline.total_wall_clock_ms,
      candidate: candidate.total_wall_clock_ms,
      format: formatDuration,
      higherIsBetter: false,
    },
  ];

  return (
    <section className="overflow-x-auto rounded-xl border border-surface-2 bg-surface-1 p-4">
      <h2 className="mb-3 text-sm font-medium text-ink-1">Side by side</h2>
      <table className="w-full min-w-[36rem] text-left text-xs">
        <thead>
          <tr className="text-[0.6875rem] text-ink-3">
            <th className="pb-2 font-normal">Metric</th>
            <th className="pb-2 font-normal">
              <ModelHeading run={baseline} role="Baseline" />
            </th>
            <th className="pb-2 font-normal">
              <ModelHeading run={candidate} role="Candidate" />
            </th>
            <th className="pb-2 text-right font-normal">Difference</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <MetricRow key={row.label} {...row} />
          ))}
        </tbody>
      </table>
    </section>
  );
}

function ModelHeading({ run, role }: { run: Run; role: string }) {
  return (
    <span className="block">
      <span className="block text-ink-1">{role}</span>
      <span className="block truncate font-mono text-[0.625rem]" title={run.model_key}>
        {run.model_display_name}
      </span>
      {/* The same handle the reuse picker showed, so the side you selected can
          be confirmed against the run it came from. */}
      <span className="block font-mono text-[0.625rem] text-ink-3" title={run.id}>
        {run.short_id}
      </span>
    </span>
  );
}

function MetricRow({
  label,
  help,
  baseline,
  candidate,
  format,
  formatDelta,
  higherIsBetter,
}: {
  label: string;
  help: string;
  baseline: number;
  candidate: number;
  format: (value: number) => string;
  formatDelta?: (value: number) => string;
  higherIsBetter: boolean | null;
}) {
  const delta = candidate - baseline;
  // Compared as *rendered*, not as stored. Two values that print identically
  // have no difference worth showing, and a raw comparison produces "+0" — a
  // difference the reader can see is not there, in the colour of a regression.
  const identical = format(baseline) === format(candidate);
  // Zero is neither better nor worse, and neither is any delta on a metric with
  // no preferred direction. Both stay uncoloured rather than defaulting green.
  const tone =
    identical || higherIsBetter === null
      ? "text-ink-2"
      : delta > 0 === higherIsBetter
        ? "text-[var(--color-improve)]"
        : "text-[var(--color-regress)]";

  return (
    <tr className="border-t border-surface-2">
      <td className="py-2 text-ink-2" title={`${label} — ${help}`}>
        <span className="cursor-help decoration-dotted underline-offset-2 hover:underline">
          {label}
        </span>
      </td>
      <td className="tnum py-2 text-ink-1">{format(baseline)}</td>
      <td className="tnum py-2 text-ink-1">{format(candidate)}</td>
      <td className={`tnum py-2 text-right ${tone}`}>
        {identical ? "—" : `${delta > 0 ? "+" : "−"}${(formatDelta ?? format)(Math.abs(delta))}`}
      </td>
    </tr>
  );
}

function Provenance({ comparison }: { comparison: Comparison }) {
  const { baseline } = comparison;

  return (
    <details className="rounded-xl border border-surface-2 bg-surface-1 p-4">
      <summary className="cursor-pointer text-xs font-medium text-ink-1">Provenance</summary>
      <dl className="mt-3 grid gap-2 text-[0.6875rem] sm:grid-cols-2">
        {/* The run handles first: they are what identifies a side on the Runs
            page, where a fingerprint does not appear. */}
        <Entry
          label="Baseline run"
          value={
            comparison.baseline
              ? `${comparison.baseline.short_id}${comparison.baseline_reused ? " · reused" : ""}`
              : "deleted"
          }
          mono
        />
        <Entry
          label="Candidate run"
          value={
            comparison.candidate
              ? `${comparison.candidate.short_id}${comparison.candidate_reused ? " · reused" : ""}`
              : "deleted"
          }
          mono
        />
        <Entry label="Comparison" value={comparison.short_id} mono />
        <Entry label="Comparison fingerprint" value={comparison.fingerprint} mono />
        <Entry label="Baseline fingerprint" value={comparison.baseline?.fingerprint ?? "—"} mono />
        <Entry
          label="Candidate fingerprint"
          value={comparison.candidate?.fingerprint ?? "—"}
          mono
        />
        <Entry
          label="Dataset"
          value={`${comparison.dataset_slug}@${comparison.dataset_version} · ${comparison.sample_count} samples`}
        />
        {baseline && (
          <>
            <Entry
              label="Decode"
              value={`temp ${baseline.temperature} · seed ${baseline.seed} · max ${baseline.max_tokens} · ctx ${baseline.context_length}`}
            />
            <Entry
              label="Sampler"
              value={`top-k ${baseline.top_k} · top-p ${baseline.top_p} · min-p ${baseline.min_p} · repeat penalty ${baseline.repeat_penalty}`}
            />
            <Entry label="Reasoning" value={baseline.reasoning_effort} />
          </>
        )}
        <Entry
          label="Interval"
          value={`${Math.round(comparison.ci_confidence * 100)}% percentile bootstrap · ${comparison.bootstrap_iterations.toLocaleString()} resamples · fixed seed`}
        />
        <Entry label="Started" value={comparison.started_at ?? "—"} />
        <Entry label="Completed" value={comparison.completed_at ?? "—"} />
      </dl>
      <p className="mt-3 text-[0.6875rem] leading-relaxed text-ink-3">
        Both sides carry the same decode parameters by construction, so only one set is listed. The
        bootstrap is seeded from a fixed constant rather than the clock, so re-deriving this
        interval from the stored predictions gives the identical bounds on any machine.
      </p>
    </details>
  );
}

function Entry({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="min-w-0">
      <dt className="text-ink-3">{label}</dt>
      <dd className={`truncate text-ink-1 ${mono ? "font-mono" : ""}`} title={value}>
        {value}
      </dd>
    </div>
  );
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
