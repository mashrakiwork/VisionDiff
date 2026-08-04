import { useEffect } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { sampleImageUrl, TASK_TYPE_LABELS, type DatasetSample, type TaskType } from "@/lib/api";

/**
 * One Sample, large, with its Ground Truth beside it.
 *
 * The grid is for scanning; this is for actually checking. Verifying that an
 * answer key is right means reading small text in a rendered invoice, and no
 * thumbnail supports that.
 *
 * Navigation is bounded to the Samples on the current page. Paging is the
 * server's unit of work, and silently fetching the next page when you hold an
 * arrow key down would turn a look at one image into a scroll through hundreds.
 */
export function SampleLightbox({
  slug,
  samples,
  index,
  onIndexChange,
  onClose,
}: {
  slug: string;
  samples: DatasetSample[];
  index: number;
  onIndexChange: (index: number) => void;
  onClose: () => void;
}) {
  const sample = samples[index];

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
      if (event.key === "ArrowLeft" && index > 0) onIndexChange(index - 1);
      if (event.key === "ArrowRight" && index < samples.length - 1) onIndexChange(index + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, samples.length, onIndexChange, onClose]);

  // The page behind must not scroll while a full-screen overlay is open.
  useEffect(() => {
    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previous;
    };
  }, []);

  if (!sample) return null;

  const first = index === 0;
  const last = index === samples.length - 1;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Sample ${sample.sample_id}`}
      onClick={onClose}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-[1.5rem] backdrop-blur-sm"
    >
      <div
        onClick={(event) => event.stopPropagation()}
        className="flex max-h-full w-full max-w-[92rem] flex-col overflow-hidden rounded-xl border border-surface-2 bg-surface-1 shadow-2xl"
      >
        <header className="flex shrink-0 items-center justify-between gap-[1rem] border-b border-surface-2 px-[1.25rem] py-[0.75rem]">
          <div className="flex items-baseline gap-[0.75rem]">
            <h2 className="font-mono text-sm text-ink-0">{sample.sample_id}</h2>
            {sample.difficulty && (
              <span className="rounded bg-surface-2 px-[0.4rem] py-[0.1rem] text-xs text-ink-2">
                {sample.difficulty}
              </span>
            )}
            <span className="text-xs text-ink-3">
              {TASK_TYPE_LABELS[sample.task_type as TaskType] ?? sample.task_type}
            </span>
          </div>

          <div className="flex items-center gap-[0.5rem]">
            <span className="tnum text-xs text-ink-3">
              {index + 1} of {samples.length} on this page
            </span>
            <button
              onClick={onClose}
              aria-label="Close"
              className="rounded-md p-[0.35rem] text-ink-2 hover:bg-surface-2 hover:text-ink-0"
            >
              <X size="1.1rem" />
            </button>
          </div>
        </header>

        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto lg:flex-row">
          <div className="relative flex min-h-[24rem] flex-1 items-center justify-center bg-surface-0 p-[1.5rem]">
            <ArrowButton side="left" disabled={first} onClick={() => onIndexChange(index - 1)} />
            <img
              src={sampleImageUrl(slug, sample.images[0])}
              alt={sample.prompt}
              className="max-h-[78vh] max-w-full object-contain"
            />
            <ArrowButton side="right" disabled={last} onClick={() => onIndexChange(index + 1)} />
          </div>

          <aside className="w-full shrink-0 space-y-[1.25rem] border-t border-surface-2 p-[1.5rem] lg:w-[26rem] lg:border-t-0 lg:border-l">
            <section>
              <h3 className="text-xs tracking-wide text-ink-3 uppercase">Prompt</h3>
              <p className="mt-[0.5rem] text-base leading-relaxed text-ink-1">{sample.prompt}</p>
            </section>

            <section>
              <h3 className="text-xs tracking-wide text-ink-3 uppercase">Ground truth</h3>
              <pre className="mt-[0.5rem] overflow-x-auto rounded-lg bg-surface-0 p-[1rem] font-mono text-lg leading-relaxed break-words whitespace-pre-wrap text-ink-0">
                {formatGroundTruth(sample.ground_truth)}
              </pre>
            </section>

            {sample.choices && (
              <section>
                <h3 className="text-xs tracking-wide text-ink-3 uppercase">Choices</h3>
                <ul className="mt-[0.5rem] space-y-[0.25rem] text-sm text-ink-1">
                  {sample.choices.map((choice) => (
                    <li key={choice} className="font-mono">
                      {choice}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {sample.tags.length > 0 && (
              <section>
                <h3 className="text-xs tracking-wide text-ink-3 uppercase">Tags</h3>
                <div className="mt-[0.5rem] flex flex-wrap gap-[0.4rem]">
                  {sample.tags.map((tag) => (
                    <span
                      key={tag}
                      className="rounded bg-surface-2 px-[0.5rem] py-[0.15rem] font-mono text-xs text-ink-2"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </section>
            )}

            <p className="text-xs text-ink-3">
              Arrow keys move between samples on this page. Escape closes.
            </p>
          </aside>
        </div>
      </div>
    </div>
  );
}

function ArrowButton({
  side,
  disabled,
  onClick,
}: {
  side: "left" | "right";
  disabled: boolean;
  onClick: () => void;
}) {
  const Icon = side === "left" ? ChevronLeft : ChevronRight;
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      aria-label={side === "left" ? "Previous sample" : "Next sample"}
      className={`absolute top-1/2 -translate-y-1/2 rounded-full bg-surface-2/90 p-[0.6rem] text-ink-1 transition-opacity hover:bg-surface-3 disabled:pointer-events-none disabled:opacity-25 ${
        side === "left" ? "left-[0.75rem]" : "right-[0.75rem]"
      }`}
    >
      <Icon size="1.5rem" />
    </button>
  );
}

/** Ground Truth is a different shape per Task Type; render it as what it is. */
function formatGroundTruth(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value, null, 2);
}
