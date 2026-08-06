import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowRight,
  CheckCircle2,
  CircleSlash,
  ExternalLink,
  GitCompare,
  Loader2,
  PlayCircle,
  Search,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  ApiError,
  deleteComparison,
  deleteRun,
  getHistory,
  reportUrl,
  TERMINAL_COMPARISON_STATUSES,
  TERMINAL_RUN_STATUSES,
  type Comparison,
  type HistoryEntry,
  type HistoryKind,
  type Run,
} from "@/lib/api";
import {
  ComparisonDurationCell,
  DatasetCell,
  DurationCell,
  ShortIdCell,
} from "@/components/ListCells";

const KINDS = ["all", "comparison", "run"] as const;

/**
 * Everything ever measured, newest first.
 *
 * The Runs and Compare pages are for starting work and watching it. This is for
 * finding work that already happened, which is a different question: *have I
 * already measured this?* is what stops a machine spending twenty minutes
 * re-deriving a number already on disk.
 *
 * Comparisons and runs share one timeline rather than sitting in two lists. A
 * comparison and the two runs it created happened within seconds of each other,
 * and splitting them makes the reader rebuild that ordering by comparing
 * timestamps across two scrollbars.
 *
 * The filter, the search and the page all live in the URL, so a filtered archive
 * is linkable and survives a refresh. All three are query parameters rather than
 * path sections, deliberately: a section change resets the parameters under it,
 * which would drop the search the moment you narrowed to runs.
 */
export function HistoryPage({
  params,
  onParamsChange,
  onOpen,
}: {
  params: Record<string, string>;
  onParamsChange: (patch: Record<string, string | undefined>) => void;
  onOpen: (page: "runs" | "compare", id: string) => void;
}) {
  // An unrecognised value falls back rather than rendering an empty archive: a
  // hand-edited URL should never look like "nothing has been measured".
  const kind: HistoryKind = KINDS.includes(params.kind as HistoryKind)
    ? (params.kind as HistoryKind)
    : "all";
  const search = params.q ?? "";
  const page = Math.max(1, Number(params.page ?? "1") || 1);

  // Typed into immediately, committed on submit. Firing a query per keystroke
  // against SQLite while a run may be writing a prediction a second is a good
  // way to make the archive feel slower than the thing it is indexing.
  const [draft, setDraft] = useState(search);

  const limit = 40;
  const history = useQuery({
    queryKey: ["history", kind, search, page],
    queryFn: () => getHistory({ kind, q: search, offset: (page - 1) * limit, limit }),
    refetchInterval: (query) => (query.state.data?.entries.some(isRunning) ? 2500 : false),
  });

  const data = history.data;
  const pages = data ? Math.max(1, Math.ceil(data.total / limit)) : 1;

  const counts: Record<HistoryKind, number | undefined> = {
    all: data ? data.comparison_count + data.run_count : undefined,
    comparison: data?.comparison_count,
    run: data?.run_count,
  };

  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-lg font-semibold text-ink-0">History</h1>
        <p className="mt-0.5 max-w-3xl text-sm text-ink-2">
          Every comparison and every run, in the order they happened. This is the archive — the
          place to answer &ldquo;have I already measured this?&rdquo; before spending the GPU time
          again. A row opens what it is about; a finished comparison also carries a link straight to
          its self-contained report.
        </p>
      </header>

      <div className="flex flex-wrap items-center gap-3">
        <div className="flex gap-1">
          {(
            [
              ["all", "Everything"],
              ["comparison", "Comparisons"],
              ["run", "Runs"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              onClick={() =>
                onParamsChange({
                  kind: value === "all" ? undefined : value,
                  // Paging belongs to the filter that produced it: page 3 of the
                  // runs is not page 3 of everything. The search deliberately
                  // survives — narrowing a search to one kind is the whole point.
                  page: undefined,
                })
              }
              className={`rounded-md px-3 py-1.5 text-xs transition-colors ${
                kind === value
                  ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                  : "bg-surface-2 text-ink-2 hover:bg-surface-3"
              }`}
            >
              {label}
              {counts[value] !== undefined && (
                <span className="tnum ml-1.5 opacity-60">{counts[value]}</span>
              )}
            </button>
          ))}
        </div>

        <form
          className="flex flex-1 items-center gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            onParamsChange({ q: draft.trim() || undefined, page: undefined });
          }}
        >
          <label className="relative flex min-w-52 flex-1 items-center">
            <Search size="0.8125rem" className="absolute left-2.5 text-ink-3" />
            <input
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="Model, dataset, verdict, or a run's short id"
              className="w-full rounded-md border border-surface-2 bg-surface-0 py-1.5 pr-3 pl-8 text-xs text-ink-0 placeholder:text-ink-3 focus:border-[var(--color-accent)] focus:outline-none"
            />
          </label>
          {search && (
            <button
              type="button"
              onClick={() => {
                setDraft("");
                onParamsChange({ q: undefined, page: undefined });
              }}
              className="rounded-md bg-surface-2 px-2.5 py-1.5 text-xs text-ink-1 hover:bg-surface-3"
            >
              Clear
            </button>
          )}
        </form>
      </div>

      {history.isPending && <div className="h-64 animate-pulse rounded-xl bg-surface-1" />}

      {data && data.entries.length === 0 && (
        <p className="rounded-xl border border-dashed border-surface-3 px-6 py-12 text-center text-sm text-ink-2">
          {search
            ? `Nothing in the archive matches “${search}”.`
            : "Nothing has been measured yet. Start a run or a comparison."}
        </p>
      )}

      <div className="space-y-2">
        {data?.entries.map((entry) => (
          <HistoryRow key={`${entry.kind}-${entry.id}`} entry={entry} onOpen={onOpen} />
        ))}
      </div>

      {data && pages > 1 && (
        <div className="flex items-center justify-between text-xs text-ink-2">
          <span className="tnum">
            {(page - 1) * limit + 1}–{Math.min(page * limit, data.total)} of {data.total}
          </span>
          <div className="flex gap-2">
            <PageButton
              label="Previous"
              disabled={page <= 1}
              onClick={() => onParamsChange({ page: page > 2 ? String(page - 1) : undefined })}
            />
            <PageButton
              label="Next"
              disabled={page >= pages}
              onClick={() => onParamsChange({ page: String(page + 1) })}
            />
          </div>
        </div>
      )}
    </div>
  );
}

function isRunning(entry: HistoryEntry): boolean {
  if (entry.comparison) return !TERMINAL_COMPARISON_STATUSES.includes(entry.comparison.status);
  if (entry.run) return !TERMINAL_RUN_STATUSES.includes(entry.run.status);
  return false;
}

function PageButton({
  label,
  disabled,
  onClick,
}: {
  label: string;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className="rounded-md bg-surface-2 px-3 py-1.5 text-ink-1 hover:bg-surface-3 disabled:cursor-not-allowed disabled:opacity-40 disabled:hover:bg-surface-2"
    >
      {label}
    </button>
  );
}

/**
 * The column tracks every archive row shares.
 *
 * Fixed rather than `auto` for the same reason as the runs and comparisons
 * lists: each row is its own grid, so an `auto` track sizes to that row alone
 * and the columns stagger down the page.
 *
 * Status · kind · id · subject · dataset · duration · outcome · date · delete ·
 * report. A comparison row leaves the duration track empty rather than closing
 * it up, so a run and a comparison read down the same columns.
 */
const ROW_GRID =
  "grid grid-cols-[1.25rem_1.25rem_4.5rem_minmax(0,1fr)_11.5rem_8.5rem_9rem_6.75rem_2rem_7.5rem] " +
  "lg:grid-cols-[1.25rem_5.5rem_4.5rem_minmax(0,1fr)_11.5rem_8.5rem_9rem_6.75rem_2rem_7.5rem] " +
  "items-center";

/**
 * One row of the archive.
 *
 * The row opens the thing on the page that owns it — Compare for a comparison,
 * Runs for a run — and a finished comparison additionally carries **Open
 * report** at its end, because the self-contained file is what someone comes to
 * the archive to fetch and send on. Two destinations, so both are explicit: the
 * report is a labelled, accented control rather than a bare icon, and it is a
 * real link, so middle-click opens it in a background tab and hovering shows
 * where it goes.
 *
 * Deletion works exactly as it does on the list the row came from, and for the
 * same reason the archive exists at all: this is the only screen that browses
 * everything, so it is where you find the thing you want gone, and sending you
 * to another tab to remove what you are already looking at is a worse outcome
 * than the accident a missing control was meant to prevent. The safeguard is the
 * confirmation rather than the absence — nothing is removed by a single click,
 * and the confirmation names what it costs.
 */
function HistoryRow({
  entry,
  onOpen,
}: {
  entry: HistoryEntry;
  onOpen: (page: "runs" | "compare", id: string) => void;
}) {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);

  const { comparison, run } = entry;
  const hasReport = comparison?.status === "completed";
  const label = comparison
    ? `${comparison.baseline?.model_display_name ?? "?"} against ${comparison.candidate?.model_display_name ?? "?"}`
    : `run ${run?.short_id ?? entry.id}`;
  const running = isRunning(entry);

  const remove = useMutation({
    // The two endpoints answer with different shapes and neither answer is
    // used, so this discards both rather than widening the mutation's type to a
    // union nothing reads.
    mutationFn: async (): Promise<void> => {
      if (comparison) await deleteComparison(comparison.id);
      else await deleteRun(entry.id);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["history"] });
      // Both working lists keep a tail of the same rows, and deleting a run
      // changes every comparison's sides while deleting a comparison changes
      // every run's "in N comparisons" count. Neither is worth reasoning about
      // per case, so both are refetched either way.
      queryClient.invalidateQueries({ queryKey: ["runs"] });
      queryClient.invalidateQueries({ queryKey: ["comparisons"] });
      setConfirming(false);
    },
  });

  return (
    <div className="relative overflow-hidden rounded-lg border border-surface-2 bg-surface-1 hover:bg-surface-2">
      {!confirming && (
        <button
          onClick={() => onOpen(comparison ? "compare" : "runs", entry.id)}
          aria-label={`Open ${label}`}
          className="absolute inset-0 cursor-pointer"
        />
      )}

      {confirming ? (
        <div className="relative flex flex-wrap items-center justify-end gap-2 px-4 py-3">
          {/* What it costs, at the moment of confirming. A comparison is a
              conclusion and its runs survive; a run is the measurement, and the
              comparisons resting on it lose that side's raw answers. */}
          <span className="mr-auto text-xs text-ink-2">
            {comparison
              ? `Delete comparison ${comparison.short_id}? Both of its runs are kept.`
              : run && run.comparison_count > 0
                ? `Delete run ${run.short_id} permanently? ${run.comparison_count} comparison${
                    run.comparison_count === 1 ? "" : "s"
                  } will lose this side's answers.`
                : `Delete run ${run?.short_id ?? ""} permanently?`}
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
          {comparison ? (
            <ComparisonStatusIcon status={comparison.status} />
          ) : (
            <RunStatusIcon status={run?.status ?? "queued"} />
          )}

          {/* The word drops below `lg` and the icon carries the distinction, so a
              narrower window spends the width on model names instead. */}
          <span className="flex items-center gap-1.5 text-[0.6875rem] text-ink-3">
            {comparison ? <GitCompare size="0.6875rem" /> : <PlayCircle size="0.6875rem" />}
            <span className="hidden lg:inline">{comparison ? "comparison" : "run"}</span>
          </span>

          <ShortIdCell value={comparison?.short_id ?? run?.short_id ?? ""} title={entry.id} />

          {comparison ? (
            <ComparisonSummary comparison={comparison} />
          ) : run ? (
            <span className="min-w-0 truncate text-sm text-ink-1">{run.model_display_name}</span>
          ) : (
            <span />
          )}

          <DatasetCell slug={comparison?.dataset_slug ?? run?.dataset_slug ?? ""} />
          {comparison ? (
            <ComparisonDurationCell comparison={comparison} />
          ) : (
            <DurationCell ms={run?.total_wall_clock_ms ?? 0} />
          )}

          <span className="justify-self-end text-xs whitespace-nowrap">
            {comparison ? <VerdictCell comparison={comparison} /> : <ScoreCell run={run} />}
          </span>

          <span className="tnum justify-self-end text-xs whitespace-nowrap text-ink-3">
            {new Date(entry.at).toLocaleString(undefined, {
              month: "short",
              day: "numeric",
              hour: "2-digit",
              minute: "2-digit",
            })}
          </span>

          {/* Ahead of the report link rather than after it: the report is the
              row's edge-to-edge destination, and an icon stranded to the right
              of a full-height accent block would read as part of it. */}
          <button
            onClick={() => setConfirming(true)}
            disabled={running}
            title={
              running
                ? "Cancel it before deleting it"
                : comparison
                  ? "Delete this comparison. Both of its runs are kept."
                  : "Delete this run permanently"
            }
            aria-label={`Delete ${label}`}
            className="pointer-events-auto justify-self-end rounded-md p-1.5 text-ink-3 hover:bg-surface-3 hover:text-[var(--color-regress)] disabled:cursor-not-allowed disabled:opacity-30 disabled:hover:bg-transparent disabled:hover:text-ink-3"
          >
            <Trash2 size="0.875rem" />
          </button>

          {/* Straight to the self-contained file, which is what the archive is
              most often opened to fetch. Labelled and full height rather than a
              bare icon: it sits on top of a row-sized target that goes somewhere
              different, so what separates the two has to be obvious before the
              click rather than after. The negative margins cancel the row's own
              padding, so the control reaches the row's edges instead of floating
              short of them. */}
          {hasReport && comparison ? (
            <a
              href={reportUrl(comparison.id, "html")}
              target="_blank"
              rel="noreferrer"
              title="Open the self-contained HTML report in a new tab"
              aria-label={`Open the report for ${label}`}
              className="pointer-events-auto -my-3 -mr-4 flex items-center justify-center gap-1.5 self-stretch bg-[var(--color-accent)] text-xs font-medium text-surface-0 transition-opacity hover:opacity-90"
            >
              <ExternalLink size="0.8125rem" />
              Open report
            </a>
          ) : (
            <span />
          )}
        </div>
      )}

      {remove.error && (
        <p className="relative px-4 pb-2 text-xs text-[var(--color-regress)]">
          {remove.error instanceof ApiError ? remove.error.message : "Could not delete this."}
        </p>
      )}
    </div>
  );
}

function ComparisonSummary({ comparison }: { comparison: Comparison }) {
  return (
    <span className="min-w-0 truncate text-sm text-ink-1">
      {comparison.baseline?.model_display_name ?? "—"}
      <ArrowRight size="0.6875rem" className="mx-1.5 inline text-ink-3" />
      {comparison.candidate?.model_display_name ?? "—"}
    </span>
  );
}

const VERDICT_STYLES = {
  improvement: { label: "IMPROVEMENT", className: "text-[var(--color-improve)]" },
  regression: { label: "REGRESSION", className: "text-[var(--color-regress)]" },
  no_change: { label: "NO CHANGE", className: "text-[var(--color-neutral)]" },
} as const;

function VerdictCell({ comparison }: { comparison: Comparison }) {
  const verdict = comparison.verdict ? VERDICT_STYLES[comparison.verdict] : null;
  if (!verdict) return <span className="text-ink-3">{comparison.status.replace(/_/g, " ")}</span>;

  return (
    <span className={`font-medium ${verdict.className}`}>
      {verdict.label}
      <span className="tnum ml-2 text-ink-2">
        {comparison.score_delta >= 0 ? "+" : ""}
        {comparison.score_delta.toFixed(3)}
      </span>
    </span>
  );
}

function ScoreCell({ run }: { run: Run | null }) {
  if (!run) return <span />;
  if (run.status !== "completed")
    return <span className="text-ink-3">{run.status.replace(/_/g, " ")}</span>;

  return (
    <span className="tnum text-ink-1">
      {run.mean_score.toFixed(3)}
      <span className="ml-2 text-ink-3">
        {run.pass_count}/{run.pass_count + run.fail_count}
      </span>
    </span>
  );
}

function ComparisonStatusIcon({ status }: { status: Comparison["status"] }) {
  if (status === "completed")
    return <CheckCircle2 size="0.9375rem" className="text-[var(--color-improve)]" />;
  if (status === "failed")
    return <XCircle size="0.9375rem" className="text-[var(--color-regress)]" />;
  if (status === "cancelled")
    return <CircleSlash size="0.9375rem" className="text-[var(--color-neutral)]" />;
  return <Loader2 size="0.9375rem" className="animate-spin text-[var(--color-accent)]" />;
}

function RunStatusIcon({ status }: { status: Run["status"] }) {
  if (status === "completed")
    return <CheckCircle2 size="0.9375rem" className="text-[var(--color-improve)]" />;
  if (status === "failed")
    return <XCircle size="0.9375rem" className="text-[var(--color-regress)]" />;
  if (status === "cancelled")
    return <CircleSlash size="0.9375rem" className="text-[var(--color-neutral)]" />;
  return <Loader2 size="0.9375rem" className="animate-spin text-[var(--color-accent)]" />;
}
