import { FileJson, Layers, Lock, Package, Scale, SlidersHorizontal } from "lucide-react";
import { sampleImageUrl, TASK_TYPE_LABELS, type Dataset, type TaskType } from "@/lib/api";

/**
 * One Dataset in the gallery.
 *
 * The thumbnail is a real Sample from the Dataset rather than an icon: what the
 * images actually look like is the single most useful thing to know before
 * choosing one, and no amount of prose substitutes for seeing one.
 *
 * The content hash is deliberately *not* here. It is load-bearing — it is
 * verified on every read and mixed into every Run Fingerprint — but it is
 * machine identity, not something anyone reads while choosing a Dataset. It
 * belongs in the Comparison Report's provenance block, where a reader is
 * actually asking "was this the same data?".
 */
export function DatasetCard({
  dataset,
  onOpen,
  onEdit,
}: {
  dataset: Dataset;
  onOpen: () => void;
  /** Opens the settings dialog. Absent for anything that cannot be changed. */
  onEdit?: () => void;
}) {
  return (
    <article className="group flex flex-col overflow-hidden rounded-xl border border-surface-2 bg-surface-1 transition-colors hover:border-[var(--color-accent-soft)]">
      <button onClick={onOpen} aria-label={`Open ${dataset.name}`} className="block text-left">
        <div className="flex h-36 items-center justify-center overflow-hidden border-b border-surface-2 bg-surface-0">
          {dataset.thumbnail ? (
            <img
              src={sampleImageUrl(dataset.slug, dataset.thumbnail)}
              alt={`A sample from ${dataset.name}`}
              loading="lazy"
              className="h-full w-full object-cover object-top transition-transform group-hover:scale-[1.03]"
            />
          ) : (
            <Package size="1.75rem" className="text-ink-3" />
          )}
        </div>
      </button>

      <div className="flex flex-1 flex-col gap-3 p-4">
        <header className="flex items-start justify-between gap-2">
          {/* The largest type on the card, for the same reason as a model's:
              everything under it — the slug, the chips, the counts — qualifies
              the name, so the name should not be the same size as its labels. */}
          <button onClick={onOpen} className="block min-w-0 flex-1 text-left">
            <h3 className="truncate text-base font-semibold text-ink-0" title={dataset.name}>
              {dataset.name}
            </h3>
            <p className="truncate font-mono text-[0.6875rem] text-ink-3">
              {dataset.slug}@{dataset.version}
            </p>
          </button>

          {/* Editing and deleting live behind one control, because they answer
              one question — this import is wrong, now what? — and the answer is
              either "fix the label" or "start again". Locked datasets show why
              on hover instead of offering a button that would fail. */}
          {onEdit ? (
            <button
              onClick={onEdit}
              title="Edit or delete this imported dataset"
              aria-label={`Edit ${dataset.name}`}
              className="shrink-0 rounded-md p-1.5 text-ink-3 opacity-0 transition-opacity group-hover:opacity-100 hover:bg-surface-2 hover:text-ink-0 focus:opacity-100"
            >
              <SlidersHorizontal size="0.875rem" />
            </button>
          ) : (
            !dataset.is_builtin && (
              <span
                title={dataset.not_editable_reason}
                className="inline-flex shrink-0 items-center gap-1 text-[0.625rem] text-ink-3"
              >
                <Lock size="0.6875rem" />
                In use
              </span>
            )
          )}
        </header>

        <p className="line-clamp-3 text-[0.6875rem] leading-relaxed text-ink-2">
          {dataset.description}
        </p>

        <div className="flex flex-wrap items-center gap-1.5">
          {dataset.task_types.map((task) => (
            <span
              key={task}
              className="inline-flex items-center gap-1 rounded bg-[var(--color-accent-soft)]/30 px-1.5 py-0.5 text-[0.625rem] text-[var(--color-accent)]"
            >
              <FileJson size="0.6875rem" />
              {TASK_TYPE_LABELS[task as TaskType] ?? task}
            </span>
          ))}
          {/* Which of the two kinds this is, always — not only when imported.
              A "Default" dataset is one VisionDiff generated from a fixed seed,
              which is why it cannot be edited or deleted and why a run over it
              is comparable with a run taken on another machine. Saying so on the
              card is what makes the missing edit control read as a property of
              the dataset rather than as a missing feature. */}
          <span
            className="rounded bg-surface-2 px-1.5 py-0.5 text-[0.625rem] text-ink-2"
            title={
              dataset.is_builtin
                ? dataset.not_editable_reason
                : "Imported from a directory on this machine. Editable until something has been measured against it."
            }
          >
            {dataset.is_builtin ? "Default" : "Imported"}
          </span>
        </div>

        <dl className="mt-auto grid grid-cols-2 gap-2 border-t border-surface-2 pt-3 text-[0.6875rem]">
          <div>
            <dt className="flex items-center gap-1 text-ink-3">
              <Layers size="0.6875rem" />
              Samples
            </dt>
            <dd className="tnum text-ink-1">{dataset.sample_count}</dd>
          </div>
          <div className="min-w-0">
            <dt className="flex items-center gap-1 text-ink-3">
              <Scale size="0.6875rem" />
              Licence
            </dt>
            <dd className="truncate text-ink-1" title={dataset.license_name}>
              {dataset.license_name}
            </dd>
          </div>
        </dl>
      </div>
    </article>
  );
}
