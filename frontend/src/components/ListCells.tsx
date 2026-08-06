import { formatDuration } from "@/lib/format";

/**
 * The cells the Runs, Compare and History lists share.
 *
 * All three render the same three facts about a measurement — which model, over
 * which dataset, and how long it took — and all three used to render them as one
 * run-on sentence inside the title cell: *"Qwen3 VL 8B over ocr-mini · 24.4 s"*.
 * That reads fine on one row and badly on twenty, because the dataset and the
 * duration start at a different x on every line, so the eye cannot scan down
 * either of them. They are columns of the same table; they belong in tracks of
 * their own.
 *
 * Kept here rather than duplicated per page so the three lists cannot drift into
 * three slightly different ways of saying the same thing.
 */

/**
 * The dataset a row measured.
 *
 * Just the slug. It had a muted *over* in front of it for one revision, on the
 * theory that a column with no header needs a word to say what it is; the slugs
 * are distinctive enough that it did not, and the preposition was reading as
 * part of the sentence it had just been pulled out of.
 */
export function DatasetCell({ slug }: { slug: string }) {
  return (
    <span className="min-w-0 truncate text-sm text-ink-2" title={slug}>
      {slug}
    </span>
  );
}

/**
 * A run's inference time, right-aligned so the digits line up down the list.
 *
 * Renders an empty cell rather than nothing when there is no duration, because a
 * conditional that returns nothing at all does not leave a gap — it pulls every
 * later column one track to the left and the row stops lining up with its
 * neighbours.
 */
export function DurationCell({ ms }: { ms: number }) {
  if (!ms) return <span />;
  return (
    <span
      className="tnum justify-self-end text-sm whitespace-nowrap text-ink-2"
      title={RUN_DURATION_TITLE}
    >
      {formatDuration(ms)}
    </span>
  );
}

const RUN_DURATION_TITLE =
  "Inference time: the sum of every sample's latency. Model loading, the discarded " +
  "warm-up and scoring are not counted, so this measures the model rather than the " +
  "machinery around it.";

/**
 * A comparison's two sides, in the order they ran.
 *
 * Both times rather than one. A comparison is two measurements — that is the
 * entire point of it — and a single figure would have to be their sum, which
 * hides the thing most worth seeing: that the candidate took four times as long
 * as the baseline. The order matches the models cell to its left, so the pair
 * reads across as *this model, that long; then that model, that long*.
 *
 * A side whose run has since been deleted shows an em dash rather than a zero. A
 * zero is a duration; a missing run is not.
 */
export function ComparisonDurationCell({
  comparison,
}: {
  comparison: {
    baseline: { total_wall_clock_ms: number } | null;
    candidate: { total_wall_clock_ms: number } | null;
  };
}) {
  const baseline = comparison.baseline?.total_wall_clock_ms ?? 0;
  const candidate = comparison.candidate?.total_wall_clock_ms ?? 0;
  if (!baseline && !candidate) return <span />;

  return (
    <span
      className="tnum justify-self-end text-sm whitespace-nowrap text-ink-2"
      title={
        `Baseline ${baseline ? formatDuration(baseline) : "unknown"}, then candidate ` +
        `${candidate ? formatDuration(candidate) : "unknown"}. ${RUN_DURATION_TITLE} ` +
        "A reused side spent its time earlier."
      }
    >
      {baseline ? formatDuration(baseline) : "—"}
      <span className="mx-1 text-ink-3">→</span>
      {candidate ? formatDuration(candidate) : "—"}
    </span>
  );
}

/**
 * The eight-character handle that tells two otherwise identical rows apart.
 *
 * In a track of its own on all three lists. Monospaced, so the columns of hex
 * line up character for character and a row can be matched to an option in the
 * comparison's reuse picker by eye.
 */
export function ShortIdCell({ value, title }: { value: string; title?: string }) {
  return (
    <span className="truncate font-mono text-[0.6875rem] text-ink-3" title={title ?? value}>
      {value}
    </span>
  );
}
