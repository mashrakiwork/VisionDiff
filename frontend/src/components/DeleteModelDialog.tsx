import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useDialog } from "@/lib/useDialog";
import { AlertTriangle, Loader2, X } from "lucide-react";
import { ApiError, deleteModel, getDeletionPlan, type Model } from "@/lib/api";

/**
 * Confirmation dialog for the one destructive action in VisionDiff.
 *
 * The exact filesystem path and byte count are fetched from the backend and shown
 * before anything is removed, so a 15 GB deletion is never approved blind. The
 * backend independently requires `confirm=true` and re-checks path containment —
 * this dialog is the courtesy, not the safeguard.
 */
export function DeleteModelDialog({ model, onClose }: { model: Model; onClose: () => void }) {
  const queryClient = useQueryClient();

  const {
    data: plan,
    isLoading,
    error,
  } = useQuery({
    queryKey: ["deletion-plan", model.key],
    queryFn: () => getDeletionPlan(model.key),
    retry: false,
  });

  const mutation = useMutation({
    mutationFn: () => deleteModel(model.key),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["hardware"] });
      onClose();
    },
  });

  const dialog = useDialog<HTMLDivElement>(onClose);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-xl border border-surface-3 bg-surface-1 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vd-delete-model-title"
      >
        <header className="flex items-start justify-between border-b border-surface-2 px-5 py-4">
          <div className="flex gap-3">
            <AlertTriangle size="1.25rem" className="mt-0.5 shrink-0 text-[var(--color-regress)]" />
            <div>
              <h2 id="vd-delete-model-title" className="text-sm font-semibold text-ink-0">
                Delete model from disk
              </h2>
              <p className="mt-0.5 font-mono text-xs text-ink-2">{model.qualified_key}</p>
            </div>
          </div>
          <button
            onClick={onClose}
            aria-label="Cancel the deletion"
            className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink-0"
          >
            <X size="1rem" />
          </button>
        </header>

        <div className="space-y-3 px-5 py-4 text-sm">
          {isLoading && (
            <div className="flex items-center gap-2 text-ink-2">
              <Loader2 size="0.875rem" className="animate-spin" />
              Resolving what would be removed…
            </div>
          )}

          {error && (
            <p className="text-[var(--color-regress)]">
              {error instanceof ApiError ? error.message : "Could not resolve the deletion plan."}
            </p>
          )}

          {plan && (
            <>
              <Row label="Path">
                <code className="break-all text-xs text-ink-1">{plan.path}</code>
              </Row>
              <Row label="Frees">
                <span className="tnum text-ink-0">{plan.size_gb} GB</span>
              </Row>
              <Row label="Type">
                <span className="text-ink-1">{plan.is_directory ? "Directory" : "File"}</span>
              </Row>
              <p className="rounded-md bg-surface-2 px-3 py-2 text-xs text-ink-2">{plan.warning}</p>
              {model.is_loaded && (
                <p className="rounded-md bg-[var(--color-neutral-soft)]/20 px-3 py-2 text-xs text-[var(--color-neutral)]">
                  This model is currently loaded. It will be unloaded first.
                </p>
              )}
            </>
          )}

          {mutation.error && (
            <p className="text-xs text-[var(--color-regress)]">
              {mutation.error instanceof ApiError
                ? `${mutation.error.message}${mutation.error.remedy ? ` — ${mutation.error.remedy}` : ""}`
                : "Deletion failed."}
            </p>
          )}
        </div>

        <footer className="flex justify-end gap-2 border-t border-surface-2 px-5 py-3">
          <button
            onClick={onClose}
            className="rounded-md px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-2"
          >
            Cancel
          </button>
          <button
            onClick={() => mutation.mutate()}
            disabled={!plan || mutation.isPending}
            className="inline-flex items-center gap-2 rounded-md bg-[var(--color-regress)] px-3 py-1.5 text-sm font-medium text-surface-0 disabled:opacity-40"
          >
            {mutation.isPending && <Loader2 size="0.875rem" className="animate-spin" />}
            Delete {plan ? `${plan.size_gb} GB` : ""}
          </button>
        </footer>
      </div>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex gap-3">
      <span className="w-14 shrink-0 text-xs text-ink-3">{label}</span>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}
