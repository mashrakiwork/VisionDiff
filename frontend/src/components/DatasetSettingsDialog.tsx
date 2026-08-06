import { useState } from "react";
import { useDialog } from "@/lib/useDialog";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Loader2, Trash2, X } from "lucide-react";
import { ApiError, deleteDataset, editDataset, type Dataset } from "@/lib/api";

/**
 * Correcting an imported Dataset, or removing it for good.
 *
 * Both live in one dialog because they answer one question — *this import is
 * wrong, now what?* — and the answer is either "fix the label" or "start again".
 *
 * **The fields here describe the Dataset; none of them is the data.** Ground
 * Truth, Samples and images are absent on purpose: they are what a Run measured,
 * and the case for a Verdict rests on their not moving underneath it. A Dataset
 * whose *answers* are wrong is deleted and re-imported from a corrected source,
 * which really is a different Dataset because it produces different Scores. So
 * the dialog says that, rather than leaving someone hunting for a sample editor
 * that deliberately does not exist.
 *
 * Renaming still changes the Dataset's identity — the content hash covers the
 * manifest — and the dialog says that too, because it is why a cached Run will
 * not be served for the new name.
 */
export function DatasetSettingsDialog({
  dataset,
  onClose,
  onDeleted,
}: {
  dataset: Dataset;
  onClose: () => void;
  onDeleted: () => void;
}) {
  const queryClient = useQueryClient();
  const [form, setForm] = useState({
    name: dataset.name,
    description: dataset.description,
    license_name: dataset.license_name,
    license_url: dataset.license_url,
    attribution: dataset.attribution,
  });
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["datasets"] });

  const save = useMutation({
    mutationFn: () => editDataset(dataset.slug, form),
    onSuccess: () => {
      refresh();
      onClose();
    },
  });

  const remove = useMutation({
    mutationFn: () => deleteDataset(dataset.slug),
    onSuccess: () => {
      refresh();
      onDeleted();
    },
  });

  const busy = save.isPending || remove.isPending;
  const changed =
    form.name !== dataset.name ||
    form.description !== dataset.description ||
    form.license_name !== dataset.license_name ||
    form.license_url !== dataset.license_url ||
    form.attribution !== dataset.attribution;

  const dialog = useDialog<HTMLDivElement>(onClose);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="max-h-full w-full max-w-lg overflow-y-auto rounded-xl border border-surface-3 bg-surface-1 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vd-dataset-settings-title"
      >
        <header className="flex items-start justify-between border-b border-surface-2 px-5 py-4">
          <div>
            <h2 id="vd-dataset-settings-title" className="text-sm font-semibold text-ink-0">
              Edit imported dataset
            </h2>
            <p className="mt-0.5 font-mono text-xs text-ink-2">
              {dataset.slug}@{dataset.version}
            </p>
          </div>
          <button
            onClick={onClose}
            aria-label="Close without saving"
            className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink-0"
          >
            <X size="1rem" />
          </button>
        </header>

        <form
          className="space-y-3 px-5 py-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (changed) save.mutate();
          }}
        >
          <Field
            label="Name"
            value={form.name}
            onChange={(name) => setForm({ ...form, name })}
            required
          />
          <Field
            label="Description"
            value={form.description}
            onChange={(description) => setForm({ ...form, description })}
            multiline
          />
          <Field
            label="Licence"
            value={form.license_name}
            onChange={(license_name) => setForm({ ...form, license_name })}
            placeholder="unknown"
          />
          <Field
            label="Licence URL"
            value={form.license_url}
            onChange={(license_url) => setForm({ ...form, license_url })}
            placeholder="https://…"
          />
          <Field
            label="Attribution"
            value={form.attribution}
            onChange={(attribution) => setForm({ ...form, attribution })}
          />

          {/* Said here rather than discovered later: the hash moves, so a run
              already cached against the old name is not served for the new one. */}
          <p className="rounded-md bg-surface-2 px-3 py-2 text-[0.6875rem] leading-relaxed text-ink-2">
            These fields are inside the dataset&rsquo;s content hash, so saving gives it a new
            identity and a run cached under the old one will not be reused. The{" "}
            {dataset.sample_count} samples, their ground truth and their images are not editable —
            they are what a run measured. To correct the data itself, delete this dataset and import
            a corrected copy.
          </p>

          {save.error && (
            <p className="text-xs text-[var(--color-regress)]">
              {save.error instanceof ApiError
                ? `${save.error.message}${save.error.remedy ? ` — ${save.error.remedy}` : ""}`
                : "Could not save."}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-2"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={!changed || !form.name.trim() || busy}
              className="inline-flex items-center gap-2 rounded-md bg-[var(--color-accent)] px-3 py-1.5 text-sm font-medium text-surface-0 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {save.isPending && <Loader2 size="0.875rem" className="animate-spin" />}
              Save
            </button>
          </div>
        </form>

        <div className="border-t border-surface-2 px-5 py-4">
          {confirmingDelete ? (
            <div className="space-y-3">
              <div className="flex gap-3">
                <AlertTriangle
                  size="1.25rem"
                  className="mt-0.5 shrink-0 text-[var(--color-regress)]"
                />
                <div className="text-sm">
                  <p className="font-medium text-ink-0">
                    Delete &ldquo;{dataset.name}&rdquo; permanently?
                  </p>
                  {/* The images are the part that cannot be recovered: the
                      source directory this was copied from may be long gone. */}
                  <p className="mt-1 text-xs text-ink-2">
                    Removes the dataset directory from disk — {dataset.sample_count} samples and
                    their images. Built-in datasets can be regenerated from their seed; an import
                    cannot, unless you still have the folder it came from.
                  </p>
                </div>
              </div>

              {remove.error && (
                <p className="text-xs text-[var(--color-regress)]">
                  {remove.error instanceof ApiError
                    ? `${remove.error.message}${remove.error.remedy ? ` — ${remove.error.remedy}` : ""}`
                    : "Could not delete."}
                </p>
              )}

              <div className="flex justify-end gap-2">
                <button
                  onClick={() => setConfirmingDelete(false)}
                  className="rounded-md px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-2"
                >
                  Keep it
                </button>
                <button
                  onClick={() => remove.mutate()}
                  disabled={busy}
                  className="inline-flex items-center gap-2 rounded-md bg-[var(--color-regress)] px-3 py-1.5 text-sm font-medium text-surface-0 disabled:opacity-40"
                >
                  {remove.isPending && <Loader2 size="0.875rem" className="animate-spin" />}
                  Delete forever
                </button>
              </div>
            </div>
          ) : (
            <button
              onClick={() => setConfirmingDelete(true)}
              className="inline-flex items-center gap-2 rounded-md px-2 py-1.5 text-sm text-ink-2 hover:bg-[var(--color-regress-soft)]/25 hover:text-[var(--color-regress)]"
            >
              <Trash2 size="0.875rem" />
              Delete this dataset forever
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  placeholder,
  required,
  multiline,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  required?: boolean;
  multiline?: boolean;
}) {
  const className =
    "mt-1 w-full rounded-md border border-surface-2 bg-surface-0 px-3 py-1.5 text-sm " +
    "text-ink-0 placeholder:text-ink-3 focus:border-[var(--color-accent)] focus:outline-none";

  return (
    <label className="block">
      <span className="text-xs font-medium text-ink-1">{label}</span>
      {multiline ? (
        <textarea
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={placeholder}
          rows={3}
          className={`${className} resize-y`}
        />
      ) : (
        <input
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={placeholder}
          required={required}
          className={className}
        />
      )}
    </label>
  );
}
