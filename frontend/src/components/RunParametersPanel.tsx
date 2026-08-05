import { useState } from "react";
import { ChevronRight } from "lucide-react";
import {
  DEFAULT_RUN_PARAMETERS,
  PROMPT_HEADROOM_TOKENS,
  type ReasoningEffort,
  type RunParameters,
} from "@/lib/api";

/**
 * The decode parameters a run executes under, editable.
 *
 * These are conditions, not app policy. VisionDiff compares models; it should not
 * quietly decide how much room they get to answer in. A model that needs four
 * thousand tokens to count triangles is expensive, and that is a result worth
 * recording — not something to hide behind a cap someone else chose.
 *
 * What VisionDiff does insist on is that the conditions are *fixed and stated*.
 * They feed the run fingerprint, so two runs at different settings are correctly
 * not interchangeable, and they appear in the report's provenance.
 *
 * Shared by the Runs page and the Compare page, which is more than convenience:
 * both sides of a comparison run under one set of these, and a candidate given a
 * bigger budget than its baseline would not be a comparison at all. One component
 * and one default object means there is no second place for them to drift.
 *
 * Collapsed by default: the defaults are reproducible and fine for most work, and
 * a form that opens with eight numeric fields invites fiddling with settings the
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

export function RunParametersPanel({
  value,
  onChange,
  scope = "run",
}: {
  value: RunParameters;
  onChange: (next: RunParameters) => void;
  /** Wording only: a comparison applies one set of conditions to both sides. */
  scope?: "run" | "comparison";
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
              hint="0 is greedy decoding"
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
            {scope === "comparison"
              ? "Both models run under these exact settings — a candidate given a bigger budget than its baseline would not be a comparison at all."
              : "Both sides of a comparison run under these exact settings."}{" "}
            They are part of the run&apos;s fingerprint, so a run at a different budget is a
            different experiment rather than a contradictory result. Whatever a model spends within
            the budget is measured and reported; if it runs out before answering, that sample is
            marked <span className="text-[var(--color-neutral)]">cut off</span> rather than counted
            as a wrong answer.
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
