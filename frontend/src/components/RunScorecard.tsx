import { Activity, Brain, Coins, Gauge, MemoryStick, Target, Timer } from "lucide-react";
import { TASK_TYPE_LABELS, type Run, type TaskType } from "@/lib/api";
import { formatDuration } from "@/lib/format";

/**
 * The aggregated result of one Run.
 *
 * Deliberately shows the denominator everywhere. "84%" on its own invites the
 * reader to treat a 120-sample result as precise; "101 / 120" does not. The
 * confidence interval that makes this properly honest arrives with the Verdict
 * in M4 — until then the breakdowns are the guard against over-reading a single
 * number.
 */
export function RunScorecard({ run }: { run: Run }) {
  const total = run.pass_count + run.fail_count;
  const byTask = run.scorecard.by_task_type ?? {};
  const byDifficulty = run.scorecard.by_difficulty ?? {};

  const truncated = run.scorecard.truncated_count ?? 0;

  return (
    <div className="space-y-4">
      {truncated > 0 && (
        <div className="rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 px-4 py-3 text-xs leading-relaxed text-[var(--color-neutral)]">
          <p className="font-medium">
            {truncated} of {run.sample_count} samples were cut off at the token limit before the
            model answered.
          </p>
          <p className="mt-1 text-ink-2">
            They score zero, so the mean below understates this model by an unknown amount. This is
            the signature of a reasoning model spending its budget thinking. Raise{" "}
            <code className="font-mono">Max tokens</code> in the run parameters and re-run before
            reading anything into the score — the budget was {run.max_tokens} tokens and the
            hungriest sample used {run.scorecard.max_reasoning_tokens ?? "?"} on reasoning alone.
          </p>
        </div>
      )}

      <dl className="grid gap-3 rounded-xl border border-surface-2 bg-surface-1 p-4 sm:grid-cols-4">
        <Metric
          icon={Target}
          label="Mean score"
          value={run.mean_score.toFixed(3)}
          sub={`${run.pass_count} / ${total} passed`}
        />
        <Metric
          icon={Timer}
          label="Mean latency"
          value={`${Math.round(run.mean_latency_ms)} ms`}
          sub={`${Math.round(run.mean_ttft_ms)} ms to first token`}
        />
        <Metric
          icon={Gauge}
          label="Throughput"
          // Zero means LM Studio sent no usage chunk, so the count is unknown
          // rather than zero. Saying "not reported" beats printing 0.00 tok/s.
          value={
            run.mean_tokens_per_second > 0 ? `${run.mean_tokens_per_second.toFixed(1)} tok/s` : "—"
          }
          sub={run.mean_tokens_per_second > 0 ? "decode rate" : "not reported by LM Studio"}
        />
        <Metric
          icon={Activity}
          label="Wall clock"
          value={formatDuration(run.total_wall_clock_ms)}
          sub={run.error_count > 0 ? `${run.error_count} sample errors` : "no sample errors"}
        />
      </dl>

      {/* Whole-card VRAM, sampled once per sample. Rendered only when it was
          actually read: zero means no NVIDIA driver to ask, and an omitted tile
          is honest where "0.0 GB" would be a measurement nobody took. The
          model's own share is the difference from the pre-load level, which is
          shown beneath rather than presented as the headline — NVML reports the
          device, and nothing separates LM Studio's bytes from the desktop's. */}
      {run.peak_vram_bytes > 0 && (
        <dl className="grid gap-3 rounded-xl border border-surface-2 bg-surface-1 p-4 sm:grid-cols-4">
          <Metric
            icon={MemoryStick}
            label="Peak VRAM"
            value={`${(run.peak_vram_bytes / 1024 ** 3).toFixed(2)} GB`}
            sub={
              run.baseline_vram_bytes > 0
                ? `${((run.peak_vram_bytes - run.baseline_vram_bytes) / 1024 ** 3).toFixed(2)} GB above idle`
                : "whole card, during inference"
            }
          />
        </dl>
      )}

      {/* Cost, reported rather than capped. What a model spends to reach an
          answer is a property of the model — the point of asking two of them the
          same question under the same budget is that both the accuracy and the
          price are comparable afterwards. */}
      {(run.scorecard.mean_tokens_out ?? 0) > 0 && (
        <dl className="grid gap-3 rounded-xl border border-surface-2 bg-surface-1 p-4 sm:grid-cols-4">
          <Metric
            icon={Coins}
            label="Tokens per answer"
            value={String(Math.round(run.scorecard.mean_tokens_out ?? 0))}
            sub={`peak ${run.scorecard.max_tokens_out ?? 0} of ${run.max_tokens} budget`}
          />
          <Metric
            icon={Brain}
            label="Reasoning tokens"
            value={
              (run.scorecard.mean_reasoning_tokens ?? 0) > 0
                ? String(Math.round(run.scorecard.mean_reasoning_tokens ?? 0))
                : "—"
            }
            sub={
              (run.scorecard.reasoning_sample_count ?? 0) > 0
                ? `${run.scorecard.reasoning_sample_count} of ${total} samples reasoned`
                : "this model does not emit reasoning"
            }
          />
          <Metric
            icon={Timer}
            label="Seconds per sample"
            value={(run.mean_latency_ms / 1000).toFixed(1)}
            sub={`${formatDuration(run.total_wall_clock_ms)} for the whole run`}
          />
          <Metric
            icon={Target}
            label="Score per 1k tokens"
            // Accuracy against what it cost to get there. A model that matches
            // another's score for a tenth of the tokens is the better model on a
            // dimension the mean score alone cannot show.
            value={
              (run.scorecard.mean_tokens_out ?? 0) > 0
                ? ((run.mean_score / (run.scorecard.mean_tokens_out ?? 1)) * 1000).toFixed(2)
                : "—"
            }
            sub="accuracy per unit of spend"
          />
        </dl>
      )}

      {Object.keys(byTask).length > 0 && (
        <Breakdown
          title="By task type"
          entries={Object.entries(byTask).map(([key, value]) => [
            TASK_TYPE_LABELS[key as TaskType] ?? key,
            value,
          ])}
        />
      )}

      {Object.keys(byDifficulty).length > 0 && (
        <Breakdown
          title="By difficulty"
          note="Each bundled dataset mixes three bands, so a model that only fails the hard third is a different finding from one that fails evenly."
          entries={DIFFICULTY_ORDER.filter((band) => band in byDifficulty).map((band) => [
            band,
            byDifficulty[band],
          ])}
        />
      )}
    </div>
  );
}

/** Easy first: alphabetical would put "hard" before "medium", which reads wrong. */
const DIFFICULTY_ORDER = ["easy", "medium", "hard"];

function Breakdown({
  title,
  note,
  entries,
}: {
  title: string;
  note?: string;
  entries: [string, number][];
}) {
  return (
    <div className="rounded-xl border border-surface-2 bg-surface-1 p-4">
      <h3 className="text-xs font-medium text-ink-1">{title}</h3>
      {note && <p className="mt-0.5 text-[0.6875rem] leading-relaxed text-ink-3">{note}</p>}
      <div className="mt-3 space-y-2">
        {entries.map(([label, score]) => (
          <div key={label} className="flex items-center gap-3">
            <span className="w-28 shrink-0 truncate text-xs text-ink-2" title={label}>
              {label}
            </span>
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-surface-2">
              <div
                className="h-full rounded-full bg-[var(--color-accent)]"
                style={{ width: `${Math.max(score * 100, 1)}%` }}
              />
            </div>
            <span className="tnum w-12 shrink-0 text-right text-xs text-ink-1">
              {score.toFixed(3)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * What each metric is, for the tooltip.
 *
 * These say what the number is computed from and what would change it — not that
 * it is good, and not what was done to it. A tooltip earns its place by answering
 * "what am I looking at", which for a benchmark means naming the denominator and
 * the exclusions, because those are where a metric quietly stops meaning what it
 * appears to.
 */
const METRIC_HELP: Record<string, string> = {
  "Mean score":
    "The average scorer output across every sample, from 0 to 1. Some scorers are binary and some give partial credit, so this is not the same as the pass rate. Errored and cut-off samples count as 0 and are included here.",
  "Mean latency":
    "Average wall-clock time for one sample's request, from sending the image to the last token. Samples that errored are excluded, because a request that failed after two seconds is not a two-second answer.",
  Throughput:
    "Decode rate: completion tokens divided by the time after the first token, so encoding the image is not averaged into the generation speed. Shown as — when LM Studio sends no usage data rather than guessing.",
  "Wall clock":
    "Total request time summed across every sample. Excludes model load and the discarded warm-up, so it measures inference rather than the run.",
  "Tokens per answer":
    "Average completion tokens generated per sample, reasoning included. This is what the model spent to reach an answer, which is a property of the model worth comparing alongside accuracy.",
  "Reasoning tokens":
    "Average tokens the model emitted on its private reasoning channel before answering. Only reasoning models produce these; the count comes from LM Studio's usage report, not from parsing the text.",
  "Seconds per sample":
    "Mean latency in seconds. The same number as Mean latency, in the unit that makes a 120-sample run easy to project.",
  "Score per 1k tokens":
    "Mean score divided by mean tokens per answer, times 1000. Accuracy per unit of spend: a model matching another's score for a tenth of the tokens is better on a dimension the mean score alone cannot show.",
};

function Metric({
  icon: Icon,
  label,
  value,
  sub,
}: {
  icon: typeof Target;
  label: string;
  value: string;
  sub: string;
}) {
  const help = METRIC_HELP[label];
  return (
    <div className="min-w-0">
      <dt
        className="flex items-center gap-1.5 text-[0.6875rem] text-ink-3"
        title={help ? `${label} — ${help}` : label}
      >
        <Icon size="0.75rem" />
        <span className={help ? "decoration-dotted underline-offset-2 hover:underline" : undefined}>
          {label}
        </span>
      </dt>
      <dd className="tnum mt-0.5 truncate text-lg font-semibold text-ink-0" title={help}>
        {value}
      </dd>
      <p className="truncate text-[0.6875rem] text-ink-3" title={sub}>
        {sub}
      </p>
    </div>
  );
}
