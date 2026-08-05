import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight } from "lucide-react";
import {
  getSampleTransitions,
  sampleImageUrl,
  type SampleTransition,
  type Transition,
  type TransitionSide,
} from "@/lib/api";

const PAGE_SIZE = 20;

/**
 * The column tracks every collapsed row shares.
 *
 * Each row is its own grid, so **every track except the two answers must be a
 * fixed length**: an `auto` track sizes to that row's own content, which is the
 * flex behaviour this replaced. Fixed leading tracks plus two equal `1fr`
 * answers means the same column starts at the same x on every row, and the
 * trailing score column lands on the same right edge.
 *
 * Widths are sized to the longest real content — `both fail` for the badge,
 * `invoice-0099` for the sample id, `medium` for the difficulty band.
 */
const ROW_GRID = "grid grid-cols-[4.75rem_7rem_4rem_minmax(0,1fr)_minmax(0,1fr)_5.5rem]";

/**
 * Every sample both models answered, with the two answers side by side.
 *
 * The single-run explorer answers "was the model wrong, or was the parser?"; this
 * one answers the question a comparison actually raises — *what did the candidate
 * do differently here?* — so both raw outputs sit next to the same ground truth,
 * and both parsed values next to those. A transition that turns out to be a
 * parsing difference rather than a seeing difference is visible in one glance
 * instead of requiring two tabs.
 *
 * The filter is driven from the regression matrix above: clicking `broke` lands
 * here showing only regressions.
 */
export function TransitionTable({
  comparisonId,
  datasetSlug,
  baselineName,
  candidateName,
  transition,
  onTransitionChange,
}: {
  comparisonId: string;
  datasetSlug: string;
  baselineName: string;
  candidateName: string;
  transition: Transition | "";
  onTransitionChange: (next: Transition | "") => void;
}) {
  const [page, setPage] = useState(0);
  const [expanded, setExpanded] = useState<string | null>(null);

  // A filter change is a different result set, so the page number from the old
  // one is meaningless — and page 3 of a 4-row filter renders as empty, which
  // reads as "nothing broke".
  useEffect(() => setPage(0), [transition]);

  const { data, isLoading } = useQuery({
    queryKey: ["comparison-samples", comparisonId, transition, page],
    queryFn: () =>
      getSampleTransitions(comparisonId, {
        transition,
        offset: page * PAGE_SIZE,
        limit: PAGE_SIZE,
      }),
  });

  const pageCount = data ? Math.ceil(data.total / PAGE_SIZE) : 0;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1">
          {FILTERS.map(([value, label]) => (
            <button
              key={value || "all"}
              onClick={() => onTransitionChange(value)}
              className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                transition === value
                  ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                  : "bg-surface-2 text-ink-2 hover:bg-surface-3"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        {data && (
          <span className="tnum text-xs text-ink-3">
            {data.total} {data.total === 1 ? "sample" : "samples"}
          </span>
        )}
      </div>

      {isLoading && <div className="h-40 animate-pulse rounded-xl bg-surface-1" />}

      {data && data.samples.length === 0 && (
        <p className="rounded-xl border border-dashed border-surface-3 px-6 py-10 text-center text-sm text-ink-2">
          {EMPTY_MESSAGES[transition]}
        </p>
      )}

      {data && data.samples.length > 0 && (
        // Named columns, on the same tracks as the rows. Without them the two
        // answer columns are just two blocks of text and the reader has to
        // remember which side is which on every row.
        <div
          // A transparent border matching the rows': each row is wrapped in a
          // 1px-bordered card, and without it the header sits one pixel to the
          // left of the column it labels.
          className={`${ROW_GRID} items-baseline gap-3 border border-transparent px-3 text-[0.625rem] text-ink-3`}
          aria-hidden
        >
          <span>Transition</span>
          <span>Sample</span>
          <span>Band</span>
          <span className="truncate" title={baselineName}>
            Baseline · <span className="text-ink-2">{baselineName}</span>
          </span>
          <span className="truncate" title={candidateName}>
            Candidate · <span className="text-ink-2">{candidateName}</span>
          </span>
          <span className="justify-self-end">Score</span>
        </div>
      )}

      <div className="space-y-1.5">
        {data?.samples.map((sample) => (
          <TransitionRow
            key={sample.sample_id}
            sample={sample}
            datasetSlug={datasetSlug}
            baselineName={baselineName}
            candidateName={candidateName}
            open={expanded === sample.sample_id}
            onToggle={() => setExpanded(expanded === sample.sample_id ? null : sample.sample_id)}
          />
        ))}
      </div>

      {pageCount > 1 && (
        <div className="flex items-center justify-center gap-3 pt-1">
          <button
            onClick={() => setPage((current) => Math.max(0, current - 1))}
            disabled={page === 0}
            className="rounded-md bg-surface-2 p-1.5 text-ink-1 hover:bg-surface-3 disabled:opacity-40"
          >
            <ChevronLeft size="0.875rem" />
          </button>
          <span className="tnum text-xs text-ink-2">
            {page + 1} / {pageCount}
          </span>
          <button
            onClick={() => setPage((current) => Math.min(pageCount - 1, current + 1))}
            disabled={page >= pageCount - 1}
            className="rounded-md bg-surface-2 p-1.5 text-ink-1 hover:bg-surface-3 disabled:opacity-40"
          >
            <ChevronRight size="0.875rem" />
          </button>
        </div>
      )}
    </div>
  );
}

const FILTERS: [Transition | "", string][] = [
  ["", "All"],
  ["broke", "Broke"],
  ["fixed", "Fixed"],
  ["both_fail", "Both failed"],
  ["both_pass", "Both passed"],
];

/** Each empty state says what the absence means, rather than "no results". */
const EMPTY_MESSAGES: Record<Transition | "", string> = {
  "": "This comparison recorded no paired samples.",
  broke: "The candidate broke nothing the baseline had right.",
  fixed: "The candidate fixed nothing the baseline had wrong.",
  both_fail: "There is no sample both models failed.",
  both_pass: "There is no sample both models passed.",
};

const TRANSITION_BADGES: Record<Transition, { label: string; className: string; help: string }> = {
  fixed: {
    label: "fixed",
    className: "bg-[var(--color-improve-soft)]/40 text-[var(--color-improve)]",
    help: "The baseline failed this sample and the candidate passed it.",
  },
  broke: {
    label: "broke",
    className: "bg-[var(--color-regress-soft)]/40 text-[var(--color-regress)]",
    help: "The baseline passed this sample and the candidate failed it. A regression.",
  },
  both_pass: {
    label: "both pass",
    className: "bg-surface-2 text-ink-3",
    help: "Both models passed. Carries no information about which is better.",
  },
  both_fail: {
    label: "both fail",
    className: "bg-surface-2 text-ink-3",
    help: "Neither model passed. A shared blind spot, and where the dataset still discriminates.",
  },
};

function TransitionRow({
  sample,
  datasetSlug,
  baselineName,
  candidateName,
  open,
  onToggle,
}: {
  sample: SampleTransition;
  datasetSlug: string;
  baselineName: string;
  candidateName: string;
  open: boolean;
  onToggle: () => void;
}) {
  const badge = TRANSITION_BADGES[sample.transition];

  return (
    <div className="overflow-hidden rounded-lg border border-surface-2 bg-surface-1">
      <button
        onClick={onToggle}
        className={`w-full items-center gap-3 px-3 py-2 text-left hover:bg-surface-2 ${ROW_GRID}`}
      >
        {/* Every cell sits in a fixed track so the columns line up down the
            list. Laid out with flex, each row started its answers at a
            different x — the badge is "broke" on one row and "both fail" on the
            next, and the difficulty chip is "easy" or "medium" — so the two
            answers a reader is trying to compare never shared an edge. */}
        <span
          className={`justify-self-start rounded px-1.5 py-0.5 text-[0.625rem] font-medium ${badge.className}`}
          title={badge.help}
        >
          {badge.label}
        </span>
        <span
          className="truncate font-mono text-xs text-ink-2"
          title={`Sample ${sample.sample_id}, position ${sample.ordinal} in the dataset.`}
        >
          {sample.sample_id}
        </span>
        <span className="justify-self-start">
          {sample.difficulty && (
            <span className="rounded bg-surface-2 px-1.5 py-0.5 text-[0.625rem] text-ink-3">
              {sample.difficulty}
            </span>
          )}
        </span>

        {/* Both answers on the row itself: the transition says something changed,
            and the next question is always what. Equal tracks, so the candidate's
            answer is directly under the previous row's candidate answer. */}
        <Answer side={sample.baseline} label="B" title={baselineName} />
        <Answer side={sample.candidate} label="C" title={candidateName} />

        <span
          className="tnum justify-self-end text-xs whitespace-nowrap text-ink-2"
          title={`Baseline scored ${sample.baseline_score.toFixed(3)}, candidate ${sample.candidate_score.toFixed(3)}.`}
        >
          {sample.baseline_score.toFixed(2)} → {sample.candidate_score.toFixed(2)}
        </span>
      </button>

      {open && (
        <div className="grid gap-4 border-t border-surface-2 p-3 sm:grid-cols-[14rem_1fr]">
          <div className="space-y-2">
            {sample.images.map((path) => (
              <img
                key={path}
                src={sampleImageUrl(datasetSlug, path)}
                alt={sample.sample_id}
                className="w-full rounded-md border border-surface-2 bg-surface-0"
              />
            ))}
          </div>

          <div className="space-y-3 text-xs">
            <Field label="Prompt" value={sample.prompt} />
            <Field label="Ground truth" value={format(sample.ground_truth)} mono />

            <div className="grid gap-3 sm:grid-cols-2">
              <SideDetail heading="Baseline" name={baselineName} side={sample.baseline} />
              <SideDetail heading="Candidate" name={candidateName} side={sample.candidate} />
            </div>

            <p className="tnum text-[0.6875rem] text-ink-3">
              {sample.latency_delta_ms === 0
                ? "Both answered in the same time."
                : `The candidate was ${Math.abs(sample.latency_delta_ms / 1000).toFixed(1)} s ${
                    sample.latency_delta_ms > 0 ? "slower" : "faster"
                  } on this sample.`}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

/** One side's answer, compressed to a single line for the collapsed row. */
function Answer({
  side,
  label,
  title,
}: {
  side: TransitionSide | null;
  label: string;
  title: string;
}) {
  const text = side?.error_message || side?.raw_output.replace(/\s+/g, " ") || "";
  const truncated = Boolean(side?.score_detail.truncated);

  return (
    <span className="flex min-w-0 items-baseline gap-1.5">
      <span className="shrink-0 font-mono text-[0.625rem] text-ink-3" title={title}>
        {label}
      </span>
      <span
        className={`min-w-0 flex-1 truncate text-xs ${
          side?.outcome === "pass" ? "text-ink-1" : "text-ink-2"
        }`}
        title={text || (truncated ? "Cut off before answering." : "No answer.")}
      >
        {text || (
          <span className="text-[var(--color-neutral)]">{truncated ? "cut off" : "no answer"}</span>
        )}
      </span>
    </span>
  );
}

function SideDetail({
  heading,
  name,
  side,
}: {
  heading: string;
  name: string;
  side: TransitionSide | null;
}) {
  if (!side) {
    return (
      <div className="rounded-md border border-dashed border-surface-3 p-2.5 text-[0.6875rem] text-ink-3">
        {heading}: this run has been deleted, so its answers are gone. The transition above was
        recorded when the comparison ran and still stands.
      </div>
    );
  }

  const truncated = Boolean(side.score_detail.truncated);
  const reasoningTokens = Number(side.score_detail.reasoning_tokens ?? 0);

  return (
    <div className="space-y-2 rounded-md border border-surface-2 bg-surface-0/40 p-2.5">
      <p className="flex items-baseline justify-between gap-2">
        <span className="text-[0.6875rem] font-medium text-ink-1">{heading}</span>
        <span
          className={`text-[0.625rem] ${
            side.outcome === "pass" ? "text-[var(--color-improve)]" : "text-[var(--color-regress)]"
          }`}
        >
          {side.outcome} · {side.score.toFixed(3)}
        </span>
      </p>
      <p className="truncate font-mono text-[0.625rem] text-ink-3" title={name}>
        {name}
      </p>

      <Field
        label="Output"
        value={
          side.error_message ||
          side.raw_output ||
          (truncated ? `(cut off after ${reasoningTokens} reasoning tokens)` : "(empty)")
        }
        mono
      />
      {/* Beside the raw text, because the first question about a difference is
          whether the models differed or the parsers did. */}
      <Field label={`Parsed by ${side.scorer_name}`} value={format(side.parsed_output)} mono />
      <p className="tnum text-[0.625rem] text-ink-3">
        {Math.round(side.latency_ms)} ms · {Math.round(side.ttft_ms)} ms to first token ·{" "}
        {side.tokens_out} tokens
      </p>
    </div>
  );
}

/**
 * A labelled value.
 *
 * Plain divs rather than `dt`/`dd`: those are only valid inside a `dl`, and this
 * is used both inside the detail grid and standalone.
 */
function Field({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <span className="block text-[0.6875rem] text-ink-3">{label}</span>
      <span
        className={`mt-0.5 block break-words whitespace-pre-wrap text-ink-1 ${mono ? "font-mono text-[0.6875rem]" : ""}`}
      >
        {value}
      </span>
    </div>
  );
}

function format(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}
