import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowRight,
  CheckCircle2,
  CircleSlash,
  ExternalLink,
  GitCompare,
  Loader2,
  PlayCircle,
  Search,
  XCircle,
} from "lucide-react";
import {
  getHistory,
  reportUrl,
  TERMINAL_COMPARISON_STATUSES,
  TERMINAL_RUN_STATUSES,
  type Comparison,
  type HistoryEntry,
  type HistoryKind,
  type Run,
} from "@/lib/api";
import { formatDuration } from "@/lib/format";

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
 */
const ROW_GRID =
  "grid grid-cols-[1.25rem_1.25rem_minmax(0,1fr)_10rem_7rem_7.5rem] " +
  "lg:grid-cols-[1.25rem_5.5rem_minmax(0,1fr)_10rem_7rem_7.5rem] items-center";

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
 * Deletion deliberately has no control here. The archive is where you go to find
 * something, and a trash icon on every row of a list you scroll through looking
 * for things is how measurements get lost by accident. Both detail pages keep
 * theirs.
 */
function HistoryRow({
  entry,
  onOpen,
}: {
  entry: HistoryEntry;
  onOpen: (page: "runs" | "compare", id: string) => void;
}) {
  const { comparison, run } = entry;
  const hasReport = comparison?.status === "completed";
  const label = comparison
    ? `${comparison.baseline?.model_display_name ?? "?"} against ${comparison.candidate?.model_display_name ?? "?"}`
    : `run ${run?.short_id ?? entry.id}`;

  return (
    <div className="relative overflow-hidden rounded-lg border border-surface-2 bg-surface-1 hover:bg-surface-2">
      <button
        onClick={() => onOpen(comparison ? "compare" : "runs", entry.id)}
        aria-label={`Open ${label}`}
        className="absolute inset-0 cursor-pointer"
      />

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

        {comparison ? (
          <ComparisonSummary comparison={comparison} />
        ) : run ? (
          <RunSummary run={run} />
        ) : (
          <span />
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
    </div>
  );
}

/**
 * The short id, in its own track.
 *
 * A margin rather than a space character: the id is monospaced and what follows
 * is not, so a single word space between them collapses to something that reads
 * as one token. `shrink-0` keeps it whole when the model name truncates — the id
 * is the part that has to survive, since it is the only thing that tells two
 * otherwise identical rows apart.
 */
function ShortId({ value }: { value: string }) {
  return <span className="mr-2.5 shrink-0 font-mono text-[0.6875rem] text-ink-3">{value}</span>;
}

function ComparisonSummary({ comparison }: { comparison: Comparison }) {
  return (
    <span className="flex min-w-0 items-baseline text-sm text-ink-1">
      <ShortId value={comparison.short_id} />
      <span className="min-w-0 truncate">
        {comparison.baseline?.model_display_name ?? "—"}
        <ArrowRight size="0.6875rem" className="mx-1.5 inline text-ink-3" />
        {comparison.candidate?.model_display_name ?? "—"}
        <span className="text-ink-3"> over {comparison.dataset_slug}</span>
      </span>
    </span>
  );
}

function RunSummary({ run }: { run: Run }) {
  return (
    <span className="flex min-w-0 items-baseline text-sm text-ink-1">
      <ShortId value={run.short_id} />
      <span className="min-w-0 truncate">
        {run.model_display_name}
        <span className="text-ink-3"> over {run.dataset_slug}</span>
        {run.total_wall_clock_ms > 0 && (
          <span className="text-ink-3"> · {formatDuration(run.total_wall_clock_ms)}</span>
        )}
      </span>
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
