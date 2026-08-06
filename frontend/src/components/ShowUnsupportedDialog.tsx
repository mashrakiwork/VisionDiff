import { AlertTriangle, X } from "lucide-react";
import { useDialog } from "@/lib/useDialog";

/**
 * Confirmation for turning the vision filter off.
 *
 * VisionDiff only compares models that can accept images, so a text-only model
 * appearing in the list is inert — it can be seen but never selected. Saying so
 * before the list changes prevents the reasonable conclusion that the app is
 * broken when those models refuse to be picked.
 */
export function ShowUnsupportedDialog({
  onConfirm,
  onCancel,
}: {
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const dialog = useDialog<HTMLDivElement>(onCancel);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onCancel}
    >
      <div
        className="w-full max-w-md rounded-xl border border-surface-3 bg-surface-1 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vd-unsupported-title"
      >
        <header className="flex items-start justify-between border-b border-surface-2 px-5 py-4">
          <div className="flex gap-3">
            <AlertTriangle
              size="1.1875rem"
              className="mt-0.5 shrink-0 text-[var(--color-neutral)]"
            />
            <h2 id="vd-unsupported-title" className="text-sm font-semibold text-ink-0">
              Show models VisionDiff can&apos;t use?
            </h2>
          </div>
          <button
            onClick={onCancel}
            className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink-0"
          >
            <X size="1rem" />
          </button>
        </header>

        <div className="space-y-3 px-5 py-4 text-sm text-ink-1">
          <p>
            VisionDiff compares <strong className="text-ink-0">vision models</strong> — models that
            accept images. Turning this filter off also lists text-only models found on your
            machine.
          </p>
          <p className="rounded-md bg-surface-2 px-3 py-2 text-xs text-ink-2">
            Those models cannot be selected for a Comparison. They are shown for reference only, so
            you can see what else is taking up disk space.
          </p>
        </div>

        <footer className="flex justify-end gap-2 border-t border-surface-2 px-5 py-3">
          <button
            onClick={onCancel}
            className="rounded-md px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-2"
          >
            Keep vision only
          </button>
          <button
            onClick={onConfirm}
            className="rounded-md bg-surface-3 px-3 py-1.5 text-sm font-medium text-ink-0 hover:bg-ink-3/40"
          >
            Show all models
          </button>
        </footer>
      </div>
    </div>
  );
}
