import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, ChevronLeft, ChevronRight, CircleSlash, XCircle } from "lucide-react";
import { getPredictions, sampleImageUrl, type RunPrediction } from "@/lib/api";

const PAGE_SIZE = 20;

/**
 * The column tracks every collapsed row shares.
 *
 * Each row is its own grid, so every track except the answer must be a fixed
 * length — an `auto` track sizes to that row's own content, which is the flex
 * behaviour this replaced. Same tracks and same reasoning as the comparison's
 * transition list, one column narrower because there is only one answer.
 */
const ROW_GRID = "grid grid-cols-[1.25rem_7rem_4rem_minmax(0,1fr)_4rem_2.75rem]";

/**
 * What a difficulty band means. The bands are a property of how the sample was
 * generated, not a judgement made after the fact, so they can be stated exactly.
 */
const DIFFICULTY_HELP: Record<string, string> = {
  easy: "Clean render: high contrast, no rotation, few distractors. Generated this way deliberately, not classified afterwards.",
  medium:
    "Mild degradation: slight rotation, added grain, or more distractor shapes than the easy band.",
  hard: "Heaviest degradation the generator applies: rotation, grain, uneven exposure and the most distractors. A model that only fails this band is a different finding from one that fails evenly.",
};

/**
 * Every Sample the Model answered, with its Ground Truth beside it.
 *
 * Opens on the whole Dataset in evaluation order, which is the view that matches
 * what the Run actually did; the filters narrow from there. Expanding a row shows
 * the raw output *and* the value the Scorer parsed out of it, because the first
 * question about a wrong answer is always whether the Model was wrong or the
 * parser was.
 */
export function PredictionTable({ runId, datasetSlug }: { runId: string; datasetSlug: string }) {
  const [outcome, setOutcome] = useState<"" | "fail" | "pass">("");
  const [page, setPage] = useState(0);
  const [expanded, setExpanded] = useState<string | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ["predictions", runId, outcome, page],
    queryFn: () => getPredictions(runId, { outcome, offset: page * PAGE_SIZE, limit: PAGE_SIZE }),
  });

  const setFilter = (next: "" | "fail" | "pass") => {
    setOutcome(next);
    setPage(0);
  };

  const pageCount = data ? Math.ceil(data.total / PAGE_SIZE) : 0;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex gap-1">
          {(
            [
              ["", "All"],
              ["pass", "Passes"],
              ["fail", "Failures"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value || "all"}
              onClick={() => setFilter(value)}
              className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                outcome === value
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

      {data && data.predictions.length === 0 && (
        <p className="rounded-xl border border-dashed border-surface-3 px-6 py-10 text-center text-sm text-ink-2">
          {outcome === "fail"
            ? "Nothing failed. Every sample passed."
            : outcome === "pass"
              ? "Nothing passed. Every sample failed."
              : "This run recorded no samples."}
        </p>
      )}

      {data && data.predictions.length > 0 && (
        <div
          // A transparent border matching the rows': each row is wrapped in a
          // 1px-bordered card, and without it the header sits one pixel to the
          // left of the column it labels.
          className={`${ROW_GRID} items-baseline gap-3 border border-transparent px-3 text-[0.625rem] text-ink-3`}
          aria-hidden
        >
          <span />
          <span>Sample</span>
          <span>Band</span>
          <span>Model output</span>
          <span />
          <span className="justify-self-end">Score</span>
        </div>
      )}

      <div className="space-y-1.5">
        {data?.predictions.map((prediction) => (
          <PredictionRow
            key={prediction.sample_id}
            prediction={prediction}
            datasetSlug={datasetSlug}
            open={expanded === prediction.sample_id}
            onToggle={() =>
              setExpanded(expanded === prediction.sample_id ? null : prediction.sample_id)
            }
          />
        ))}
      </div>

      {pageCount > 1 && (
        <div className="flex items-center justify-center gap-3 pt-1">
          <button
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            disabled={page === 0}
            className="rounded-md bg-surface-2 p-1.5 text-ink-1 hover:bg-surface-3 disabled:opacity-40"
          >
            <ChevronLeft size="0.875rem" />
          </button>
          <span className="tnum text-xs text-ink-2">
            {page + 1} / {pageCount}
          </span>
          <button
            onClick={() => setPage((p) => Math.min(pageCount - 1, p + 1))}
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

function PredictionRow({
  prediction,
  datasetSlug,
  open,
  onToggle,
}: {
  prediction: RunPrediction;
  datasetSlug: string;
  open: boolean;
  onToggle: () => void;
}) {
  const errored = Boolean(prediction.error_message);
  const passed = prediction.outcome === "pass";
  const truncated = Boolean(prediction.score_detail.truncated);
  const reasoningTokens = Number(prediction.score_detail.reasoning_tokens ?? 0);
  const reasoningPreview = String(prediction.score_detail.reasoning_preview ?? "");

  return (
    <div className="overflow-hidden rounded-lg border border-surface-2 bg-surface-1">
      <button
        onClick={onToggle}
        className={`w-full items-center gap-3 px-3 py-2 text-left hover:bg-surface-2 ${ROW_GRID}`}
      >
        {/* Fixed tracks so the answers line up down the list. The difficulty
            chip is absent on some samples and three different widths on the
            rest, which under flex pushed every following column somewhere new. */}
        <span
          className={`justify-self-center ${
            errored
              ? "text-[var(--color-neutral)]"
              : passed
                ? "text-[var(--color-improve)]"
                : "text-[var(--color-regress)]"
          }`}
        >
          {errored ? (
            <CircleSlash size="0.875rem" />
          ) : passed ? (
            <CheckCircle2 size="0.875rem" />
          ) : (
            <XCircle size="0.875rem" />
          )}
        </span>
        <span
          className="truncate font-mono text-xs text-ink-2"
          title={`Sample ${prediction.sample_id}, position ${prediction.ordinal} in the dataset. Samples run in this order.`}
        >
          {prediction.sample_id}
        </span>
        <span className="justify-self-start">
          {prediction.difficulty && (
            <span
              className="rounded bg-surface-2 px-1.5 py-0.5 text-[0.625rem] text-ink-3"
              title={DIFFICULTY_HELP[prediction.difficulty] ?? prediction.difficulty}
            >
              {prediction.difficulty}
            </span>
          )}
        </span>
        <span
          className="min-w-0 truncate text-xs text-ink-1"
          title={
            errored
              ? `The request failed: ${prediction.error_message}`
              : prediction.raw_output ||
                "The model produced no text on the answer channel for this sample."
          }
        >
          {errored ? prediction.error_message : prediction.raw_output.replace(/\s+/g, " ") || "—"}
        </span>
        {/* An empty track when nothing was cut off, rather than a collapsing
            one: the score has to stay in the same column either way. */}
        <span className="justify-self-start">
          {truncated && (
            <span
              className="rounded bg-[var(--color-neutral-soft)]/30 px-1.5 py-0.5 text-[0.625rem] text-[var(--color-neutral)]"
              title={`Hit max_tokens after ${reasoningTokens} reasoning tokens, before producing an answer. Scored zero, but the model never got to answer.`}
            >
              cut off
            </span>
          )}
        </span>
        <span
          className="tnum justify-self-end text-xs text-ink-2"
          title={`Score ${prediction.score.toFixed(3)} from the ${prediction.scorer_name} scorer, on a 0–1 scale. Expand the row to see what it parsed out of the model's text.`}
        >
          {prediction.score.toFixed(2)}
        </span>
      </button>

      {open && (
        <div className="grid gap-4 border-t border-surface-2 p-3 sm:grid-cols-[14rem_1fr]">
          <div className="space-y-2">
            {prediction.images.map((path) => (
              <img
                key={path}
                src={sampleImageUrl(datasetSlug, path)}
                alt={prediction.sample_id}
                className="w-full rounded-md border border-surface-2 bg-surface-0"
              />
            ))}
          </div>

          <dl className="space-y-2.5 text-xs">
            <Field label="Prompt" value={prediction.prompt} />
            <Field label="Ground truth" value={format(prediction.ground_truth)} mono />

            {truncated && (
              <p className="rounded-md bg-[var(--color-neutral-soft)]/20 px-2.5 py-2 text-[0.6875rem] leading-relaxed text-[var(--color-neutral)]">
                Cut off at the <code className="font-mono">max_tokens</code> limit after{" "}
                {reasoningTokens} reasoning tokens, before it produced an answer. This scores zero
                because there is nothing to score — but it is not a wrong answer, and a run with
                many of these is measuring the token budget rather than the model.
              </p>
            )}

            <Field
              label="Model output"
              value={
                prediction.raw_output || (truncated ? "(never reached — see above)" : "(empty)")
              }
              mono
            />

            {reasoningPreview && (
              <Field
                label={`Reasoning (first ${reasoningPreview.length} chars of ${reasoningTokens} tokens)`}
                value={reasoningPreview}
                mono
              />
            )}
            {/* Shown next to the raw text because the first question about a
                wrong answer is always whether the model was wrong or the parser
                was. */}
            <Field
              label={`Parsed by ${prediction.scorer_name}`}
              value={format(prediction.parsed_output)}
              mono
            />
            {Object.keys(prediction.score_detail).length > 0 && (
              <Field label="Scorer detail" value={format(prediction.score_detail)} mono />
            )}
            <div className="tnum flex gap-4 pt-1 text-[0.6875rem] text-ink-3">
              <span title="Wall clock for the whole request: encoding the image, reading the prompt, and generating every token.">
                {Math.round(prediction.latency_ms)} ms total
              </span>
              <span title="Time until the model emitted its first token. Mostly the cost of the vision encoder reading the image, which is what separates a heavy image tower from a slow decoder.">
                {Math.round(prediction.ttft_ms)} ms to first token
              </span>
              <span title="Completion tokens generated, reasoning included. Counted from LM Studio's usage report rather than by counting the text.">
                {prediction.tokens_out} tokens out
              </span>
            </div>
          </dl>
        </div>
      )}
    </div>
  );
}

function Field({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <dt className="text-[0.6875rem] text-ink-3">{label}</dt>
      <dd
        className={`mt-0.5 break-words whitespace-pre-wrap text-ink-1 ${mono ? "font-mono text-[0.6875rem]" : ""}`}
      >
        {value}
      </dd>
    </div>
  );
}

function format(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}
