import { Zap } from "lucide-react";
import type { ComparisonPreview } from "@/lib/api";

/**
 * "You have already run this" — shown before anything is pressed.
 *
 * The fingerprint is computed live as the form changes, so a result already on
 * disk is offered *before* the twenty minutes of GPU time rather than
 * discovered afterwards.
 *
 * **It offers, and never refuses.** Re-running the same pair is the only way to
 * measure a model's own run-to-run variance, and identical settings do not
 * guarantee identical answers — so the re-run is a first-class choice here, not
 * a grudging override. It takes the next `run_seq` and overwrites nothing.
 */
export function CachedComparisonBanner({
  preview,
  onOpen,
}: {
  preview: ComparisonPreview;
  onOpen: (comparisonId: string) => void;
}) {
  const [latest, ...older] = preview.cached;
  if (!latest) return null;

  return (
    <div className="rounded-lg border border-[var(--color-accent-soft)] bg-[var(--color-accent-soft)]/20 px-3 py-2.5">
      <p className="flex flex-wrap items-center gap-2 text-xs text-ink-0">
        <Zap size="0.8125rem" className="text-[var(--color-accent)]" />
        <span className="font-medium">This exact comparison has already been run.</span>
        <button
          onClick={() => onOpen(latest.id)}
          className="rounded-md bg-[var(--color-accent)] px-2.5 py-1 text-[0.6875rem] font-medium text-surface-0 transition-opacity hover:opacity-90"
        >
          View it instantly
        </button>
      </p>

      <p className="mt-1.5 text-[0.6875rem] leading-relaxed text-ink-2">
        <span className="font-mono text-ink-3">{latest.short_id}</span> ·{" "}
        {new Date(latest.created_at).toLocaleString(undefined, {
          month: "short",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
        })}{" "}
        · {latest.verdict_summary}
        {older.length > 0 && (
          <span className="text-ink-3">
            {" "}
            ({older.length} earlier {older.length === 1 ? "run" : "runs"} of the same fingerprint)
          </span>
        )}
      </p>

      <p className="mt-1.5 text-[0.6875rem] leading-relaxed text-ink-3">
        Pressing Compare anyway is a legitimate choice, not an override: identical settings do not
        guarantee identical answers, so re-running the same pair is how you measure a model&apos;s
        own run-to-run variance. It would be recorded as run #{preview.next_run_seq} of this
        fingerprint and would overwrite nothing.
      </p>
    </div>
  );
}
