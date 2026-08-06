import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, Loader2, Trash2 } from "lucide-react";
import { ApiError, clearDemo, getDemoState, loadDemo } from "@/lib/api";
import { invalidateMeasurements } from "@/lib/queries";

/**
 * Load a worked example into the archive, or take it away again.
 *
 * On the History page because that is the screen the demo exists to fill: it is
 * where an empty install looks emptiest, and where somebody who has just cloned
 * this repository first wonders whether anything works. From here every other
 * screen has something to show — a Verdict, a Regression Matrix, a Sample
 * Explorer, all three Report formats.
 *
 * **It says what it is, in the data rather than in this component.** Both models
 * are named `DEMO …` and each run carries `demo: true` in its provenance, so a
 * row exported to CSV or embedded in a self-contained HTML report still
 * announces itself with no UI left to help. A fabricated measurement that could
 * pass for a real one would be a worse failure here than in almost any other
 * project, and a banner on one screen is not a property of the data.
 *
 * The button is offered whether or not real measurements exist, and never
 * removes any: everything it writes and deletes is matched on the `demo/` model
 * key prefix.
 */
export function DemoDataPanel() {
  const queryClient = useQueryClient();
  const state = useQuery({ queryKey: ["demo"], queryFn: getDemoState });

  // The demo adds and removes runs and a comparison, which every measurement
  // view counts. Datasets too: a dataset's "N measurements" lock moves with them.
  const refresh = () => {
    invalidateMeasurements(queryClient);
    queryClient.invalidateQueries({ queryKey: ["datasets"] });
  };

  const load = useMutation({ mutationFn: loadDemo, onSuccess: refresh });
  const remove = useMutation({ mutationFn: clearDemo, onSuccess: refresh });

  const busy = load.isPending || remove.isPending;
  const loaded = state.data?.loaded ?? false;
  const error = load.error ?? remove.error;

  return (
    <div className="rounded-xl border border-dashed border-surface-3 px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-start gap-2.5">
          <FlaskConical size="0.9375rem" className="mt-0.5 shrink-0 text-ink-3" />
          <div className="min-w-0">
            <p className="text-xs font-medium text-ink-1">
              {loaded ? "Demo data is loaded" : "No GPU handy?"}
            </p>
            <p className="mt-0.5 max-w-2xl text-[0.6875rem] leading-relaxed text-ink-3">
              {loaded
                ? "Two runs and the comparison between them, over count-mini. Only the answers are synthetic — the scorers, the differ and the bootstrap interval are the real ones, so every number below was computed rather than invented."
                : "Load a worked example so the compare screen, the regression matrix and the reports have something to show. Only the model answers are synthetic; every row is labelled DEMO and nothing real is touched."}
            </p>
          </div>
        </div>

        <button
          onClick={() => (loaded ? remove.mutate() : load.mutate())}
          disabled={busy || state.isPending}
          className={`inline-flex shrink-0 items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-40 ${
            loaded
              ? "bg-surface-2 text-ink-1 hover:bg-surface-3 hover:text-[var(--color-regress)]"
              : "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)] hover:bg-[var(--color-accent-soft)]/60"
          }`}
        >
          {busy ? (
            <Loader2 size="0.8125rem" className="animate-spin" />
          ) : loaded ? (
            <Trash2 size="0.8125rem" />
          ) : (
            <FlaskConical size="0.8125rem" />
          )}
          {busy
            ? loaded
              ? "Removing…"
              : "Loading…"
            : loaded
              ? "Remove demo data"
              : "Load demo data"}
        </button>
      </div>

      {error && (
        <p className="mt-2 text-[0.6875rem] text-[var(--color-regress)]">
          {error instanceof ApiError
            ? `${error.message}${error.remedy ? ` — ${error.remedy}` : ""}`
            : "Could not change the demo data."}
        </p>
      )}
    </div>
  );
}
