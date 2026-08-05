import { Minus, TrendingDown, TrendingUp } from "lucide-react";
import type { Comparison, Verdict } from "@/lib/api";

/**
 * The one word a comparison leads with, and the evidence it rests on.
 *
 * The interval and the denominator are printed beside the word, always. A
 * verdict quoted on its own is exactly the unfalsifiable claim this tool exists
 * to replace, and the delta is deliberately not the largest thing on screen —
 * on 120 samples a two-point gap is noise, and the layout should not suggest
 * otherwise.
 */

const VERDICTS: Record<
  Verdict,
  { label: string; icon: typeof TrendingUp; tone: string; border: string; meaning: string }
> = {
  improvement: {
    label: "IMPROVEMENT",
    icon: TrendingUp,
    tone: "text-[var(--color-improve)]",
    border: "border-[var(--color-improve-soft)] bg-[var(--color-improve-soft)]/15",
    meaning:
      "The whole confidence interval sits above zero, so the candidate scored higher than the baseline by more than resampling these samples can explain.",
  },
  regression: {
    label: "REGRESSION",
    icon: TrendingDown,
    tone: "text-[var(--color-regress)]",
    border: "border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/15",
    meaning:
      "The whole confidence interval sits below zero, so the candidate scored lower than the baseline by more than resampling these samples can explain.",
  },
  no_change: {
    label: "NO CHANGE",
    icon: Minus,
    tone: "text-[var(--color-neutral)]",
    border: "border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15",
    meaning:
      "The confidence interval straddles zero. The point estimate may lean one way, and that is not enough: on a dataset this size a difference this small is what two equivalent models look like.",
  },
};

export function VerdictBanner({ comparison }: { comparison: Comparison }) {
  if (!comparison.verdict) return null;

  const { label, icon: Icon, tone, border, meaning } = VERDICTS[comparison.verdict];
  const percent = Math.round(comparison.ci_confidence * 100);
  const degenerate = comparison.ci_low === comparison.ci_high;

  return (
    <section className={`space-y-3 rounded-xl border p-5 ${border}`}>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className={`flex items-center gap-2 text-xl font-semibold tracking-tight ${tone}`}>
          <Icon size="1.25rem" />
          {label}
        </span>

        <span
          className="tnum text-lg text-ink-0"
          title="Candidate mean score minus baseline mean score, over the samples both models answered. The point estimate — reported, but never what decides the verdict."
        >
          {comparison.score_delta >= 0 ? "+" : ""}
          {comparison.score_delta.toFixed(3)}
        </span>

        <span
          className="tnum text-sm text-ink-2"
          title={`Percentile bootstrap over ${comparison.bootstrap_iterations.toLocaleString()} resamples of the paired per-sample differences, seeded from a fixed constant so re-deriving this report gives the identical bounds.`}
        >
          {percent}% CI [{comparison.ci_low >= 0 ? "+" : ""}
          {comparison.ci_low.toFixed(3)}, {comparison.ci_high >= 0 ? "+" : ""}
          {comparison.ci_high.toFixed(3)}]
        </span>

        <span className="tnum text-sm text-ink-3">n = {comparison.matrix.paired}</span>
      </div>

      <p className="max-w-3xl text-[0.6875rem] leading-relaxed text-ink-2">
        {degenerate && comparison.verdict === "no_change"
          ? `The two models scored identically on all ${comparison.matrix.paired} samples, so every resample gives the same answer and the interval has no width. That is not a statistical finding about a small difference — there was no difference in score at all.`
          : meaning}
      </p>

      <ConditionsCaveat comparison={comparison} />
      <AdjacencyCaveat comparison={comparison} />
      <TruncationCaveat comparison={comparison} />
    </section>
  );
}

/** Readable names for the decode parameters, for the mismatch warning. */
const CONDITION_LABELS: Record<string, string> = {
  temperature: "temperature",
  seed: "seed",
  max_tokens: "token budget",
  context_length: "context length",
  top_k: "top-k",
  top_p: "top-p",
  min_p: "min-p",
  repeat_penalty: "repeat penalty",
  reasoning_effort: "reasoning effort",
  prompt_template_version: "prompt template version",
  scorer_registry_version: "scorer version",
  image_normalization_version: "image normalisation version",
};

/**
 * The two sides did not decode alike.
 *
 * Allowed — forcing them equal is not automatically fairer, since a reasoning
 * model held to a terse model's budget is cut off before it answers and scores
 * zero — but it is a confound, and the point of allowing it is that it gets
 * stated rather than hidden. Named parameters, not a bare "conditions differ":
 * otherwise the reader has to go and diff two provenance blocks by eye.
 */
function ConditionsCaveat({ comparison }: { comparison: Comparison }) {
  if (comparison.conditions_match || comparison.condition_differences.length === 0) return null;

  const named = comparison.condition_differences.map((key) => CONDITION_LABELS[key] ?? key);
  const baseline = comparison.baseline;
  const candidate = comparison.candidate;

  return (
    <p className="rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/20 px-3 py-2 text-[0.6875rem] leading-relaxed text-[var(--color-neutral)]">
      <span className="font-medium">
        The two sides ran under different conditions: {named.join(", ")}.
      </span>{" "}
      <span className="text-ink-2">
        {baseline && candidate && comparison.condition_differences.includes("max_tokens") && (
          <>
            The baseline had {baseline.max_tokens} tokens per sample and the candidate{" "}
            {candidate.max_tokens}.{" "}
          </>
        )}
        Part of this delta is therefore the settings rather than the models. That can be the right
        call — equal budgets are not automatically fair when one model thinks before answering — but
        the verdict is a statement about these two models <em>under these two configurations</em>,
        not about the models alone.
      </span>
    </p>
  );
}

/**
 * One or both sides were measured at some other time.
 *
 * Cheaper than re-running and genuinely useful, but the two runs no longer share
 * whatever the machine was doing, and outputs are not deterministic at
 * temperature 0 even under an identical fingerprint. Worth a line; not worth
 * refusing.
 */
function AdjacencyCaveat({ comparison }: { comparison: Comparison }) {
  const { baseline_reused: baseline, candidate_reused: candidate } = comparison;
  if (!baseline && !candidate) return null;

  const which = baseline && candidate ? "Both sides" : baseline ? "The baseline" : "The candidate";

  return (
    <p className="rounded-lg bg-surface-2/60 px-3 py-2 text-[0.6875rem] leading-relaxed text-ink-2">
      <span className="text-ink-1">{which} reused an earlier run</span> rather than being measured
      as part of this comparison. The scores are real measurements over the same samples, so the
      pairing holds — but the two runs did not share a moment on the machine, and identical settings
      do not guarantee identical answers. If the delta is close to the size of a model&apos;s own
      run-to-run variance, run both sides fresh before leaning on it.
    </p>
  );
}

/**
 * A warning that outranks the verdict when it applies.
 *
 * A sample cut off at the token limit scores zero without being a wrong answer.
 * If one side hit that far more often than the other, the delta is partly a
 * measurement of the budget rather than of the models, and the verdict should
 * not be read until it is re-run with more room.
 */
function TruncationCaveat({ comparison }: { comparison: Comparison }) {
  const baseline = comparison.baseline?.scorecard.truncated_count ?? 0;
  const candidate = comparison.candidate?.scorecard.truncated_count ?? 0;
  if (baseline === 0 && candidate === 0) return null;

  const worst = Math.max(baseline, candidate);
  const budget = comparison.baseline?.max_tokens ?? 0;

  return (
    <p className="rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/20 px-3 py-2 text-[0.6875rem] leading-relaxed text-[var(--color-neutral)]">
      <span className="font-medium">
        Read the verdict with care: samples were cut off at the token limit — {baseline} on the
        baseline, {candidate} on the candidate.
      </span>{" "}
      <span className="text-ink-2">
        Those score zero without being wrong answers, so the side that ran out of room more often is
        understated by an unknown amount. With {worst} of {comparison.matrix.paired} affected, part
        of this delta measures the {budget}-token budget rather than the models. Raise{" "}
        <code className="font-mono">Max tokens</code> and run it again before drawing a conclusion.
      </span>
    </p>
  );
}
