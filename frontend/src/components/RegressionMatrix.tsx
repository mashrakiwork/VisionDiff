import { ArrowRight } from "lucide-react";
import type { RegressionMatrix as Matrix, Transition } from "@/lib/api";

/**
 * The two-by-two of transitions — the hero visual of a comparison.
 *
 * Read it as a contingency table: rows are what the baseline did, columns are
 * what the candidate did. The two off-diagonal cells are the whole point.
 * `broke` is the one the word *regression* refers to, and it sits where the eye
 * lands on a left-to-right reading of "baseline passed → candidate failed".
 *
 * Every cell is a filter. "Show me only what it broke" is the first thing anyone
 * asks of a regression report, and making the number itself the control is
 * shorter than making them find a dropdown that says the same word.
 *
 * Colour never carries meaning alone — each cell is labelled in words, because
 * red-versus-green is unreadable for a meaningful share of viewers and this is
 * the one figure someone will screenshot.
 */

interface CellSpec {
  transition: Transition;
  label: string;
  count: number;
  help: string;
  tone: Tone;
}

type Tone = "improve" | "regress" | "muted";

export function RegressionMatrix({
  matrix,
  baselineName,
  candidateName,
  selected,
  onSelect,
}: {
  matrix: Matrix;
  baselineName: string;
  candidateName: string;
  selected: Transition | "";
  onSelect: (transition: Transition | "") => void;
}) {
  const bothPass: CellSpec = {
    transition: "both_pass",
    label: "Both passed",
    count: matrix.both_pass,
    tone: "muted",
    help: "Neither model was troubled by these. They carry no information about which model is better, which is why the significance test below ignores them.",
  };
  const broke: CellSpec = {
    transition: "broke",
    label: "Broke",
    count: matrix.broke,
    tone: "regress",
    help: "The baseline got these right and the candidate did not. This is the cell the word regression refers to, and the one worth reading sample by sample.",
  };
  const fixed: CellSpec = {
    transition: "fixed",
    label: "Fixed",
    count: matrix.fixed,
    tone: "improve",
    help: "The candidate got these right where the baseline did not. Evidence of improvement, weighed against the broke cell rather than read on its own.",
  };
  const bothFail: CellSpec = {
    transition: "both_fail",
    label: "Both failed",
    count: matrix.both_fail,
    tone: "muted",
    help: "A shared blind spot. Often the most informative cell for deciding what to test next: it is where the dataset is still discriminating and neither model has caught up.",
  };

  const cellProps = { paired: matrix.paired, selected, onSelect };

  return (
    <section className="space-y-3 rounded-xl border border-surface-2 bg-surface-1 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-medium text-ink-1">Regression matrix</h2>
        <p className="tnum text-[0.6875rem] text-ink-3">
          {matrix.paired} {matrix.paired === 1 ? "sample" : "samples"} answered by both models
        </p>
      </div>

      {/* The axes, spelled out rather than implied by cell position. */}
      <p className="flex flex-wrap items-center gap-1.5 text-[0.6875rem] text-ink-3">
        <span className="max-w-52 truncate font-mono text-ink-2" title={baselineName}>
          {baselineName}
        </span>
        <ArrowRight size="0.6875rem" />
        <span className="max-w-52 truncate font-mono text-ink-2" title={candidateName}>
          {candidateName}
        </span>
        <span>· baseline down the rows, candidate across the columns</span>
      </p>

      <div className="grid grid-cols-[auto_1fr_1fr] gap-1.5">
        <div />
        <ColumnHead label="Candidate passed" />
        <ColumnHead label="Candidate failed" />

        <RowHead label="Baseline passed" />
        <Cell spec={bothPass} {...cellProps} />
        <Cell spec={broke} {...cellProps} />

        <RowHead label="Baseline failed" />
        <Cell spec={fixed} {...cellProps} />
        <Cell spec={bothFail} {...cellProps} />
      </div>

      <Discordance matrix={matrix} />

      {selected && (
        <button
          onClick={() => onSelect("")}
          className="text-[0.6875rem] text-[var(--color-accent)] hover:underline"
        >
          Clear filter — show all {matrix.paired} samples
        </button>
      )}
    </section>
  );
}

/**
 * What the off-diagonal split means, with its own significance test.
 *
 * Kept separate from the confidence interval above the matrix because the two
 * answer different questions, and reporting one as though it were the other is
 * an easy way to overstate a result. The interval is about the mean score; this
 * is about whether the disagreements lean one way more than a coin would.
 */
function Discordance({ matrix }: { matrix: Matrix }) {
  if (matrix.paired === 0) return null;

  const { fixed, broke, discordant, discordant_p_value: p } = matrix;

  if (discordant === 0) {
    return (
      <p className="rounded-lg bg-surface-2/60 px-3 py-2 text-[0.6875rem] leading-relaxed text-ink-2">
        The two models agreed on every one of the {matrix.paired} samples — same passes, same
        failures. There are no disagreements to weigh, so the matrix has nothing to say about which
        is better. That is not the same as the models being identical: they can still differ on
        partial credit, cost and latency, which the scorecards below do show.
      </p>
    );
  }

  return (
    <p className="rounded-lg bg-surface-2/60 px-3 py-2 text-[0.6875rem] leading-relaxed text-ink-2">
      <span className="text-ink-1">
        {fixed} fixed against {broke} broke
      </span>
      , out of {discordant} {discordant === 1 ? "disagreement" : "disagreements"}.{" "}
      {p < 0.05 ? (
        <>
          A split that lopsided arises by chance {formatChance(p)}, so the direction is unlikely to
          be noise.
        </>
      ) : (
        <>
          A coin produces a split at least this lopsided {formatChance(p)}, so this is not evidence
          of a difference on its own. Only disagreements count here — samples both models handled
          the same way say nothing about which is better, however many there are.
        </>
      )}{" "}
      {/* Never "p = 0.0000": the test cannot produce a zero, and printing one
          claims an impossibility rather than a very small number. */}
      <span className="text-ink-3">
        (exact McNemar, p {p < 0.0001 ? "< 0.0001" : `= ${p.toFixed(4)}`})
      </span>
    </p>
  );
}

/** A p-value as a frequency, which is what it actually means. */
function formatChance(p: number): string {
  if (p < 0.001) return "less than once in a thousand times";
  if (p >= 0.995) return "essentially always";
  return `about ${Math.max(Math.round(p * 100), 1)}% of the time`;
}

function ColumnHead({ label }: { label: string }) {
  return <div className="px-2 pb-0.5 text-[0.625rem] text-ink-3">{label}</div>;
}

function RowHead({ label }: { label: string }) {
  return (
    <div className="flex items-center pr-2 text-[0.625rem] whitespace-nowrap text-ink-3">
      {label}
    </div>
  );
}

const TONES: Record<Tone, { idle: string; active: string }> = {
  improve: {
    idle: "border-[var(--color-improve-soft)] bg-[var(--color-improve-soft)]/20 text-[var(--color-improve)] hover:bg-[var(--color-improve-soft)]/35",
    active:
      "border-[var(--color-improve)] bg-[var(--color-improve-soft)]/45 text-[var(--color-improve)]",
  },
  regress: {
    idle: "border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/20 text-[var(--color-regress)] hover:bg-[var(--color-regress-soft)]/35",
    active:
      "border-[var(--color-regress)] bg-[var(--color-regress-soft)]/45 text-[var(--color-regress)]",
  },
  muted: {
    idle: "border-surface-2 bg-surface-2/40 text-ink-2 hover:bg-surface-2/70",
    active: "border-surface-3 bg-surface-3/60 text-ink-1",
  },
};

function Cell({
  spec,
  paired,
  selected,
  onSelect,
}: {
  spec: CellSpec;
  paired: number;
  selected: Transition | "";
  onSelect: (transition: Transition | "") => void;
}) {
  const active = selected === spec.transition;
  const share = paired > 0 ? (spec.count / paired) * 100 : 0;
  const tone = TONES[spec.tone];

  return (
    <button
      // Pressing the selected cell again clears the filter, so the number is a
      // toggle rather than a one-way trip that needs a second control to undo.
      onClick={() => onSelect(active ? "" : spec.transition)}
      title={`${spec.label} — ${spec.help}${
        spec.count > 0 ? " Click to list only these samples." : ""
      }`}
      className={`rounded-lg border px-3 py-3 text-left transition-colors ${
        active ? tone.active : tone.idle
      }`}
    >
      <span className="tnum block text-2xl font-semibold">{spec.count}</span>
      <span className="block text-[0.6875rem] font-medium">{spec.label}</span>
      <span className="tnum block text-[0.625rem] opacity-70">
        {share.toFixed(1)}% of {paired}
      </span>
    </button>
  );
}
