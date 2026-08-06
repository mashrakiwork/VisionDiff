import { Box, Check, Download, Eye, EyeOff, Loader2, Lock, Trash2, Wrench } from "lucide-react";
import { FitBadge } from "./FitBadge";
import type { Model } from "@/lib/api";

/**
 * One Model in the catalog, in either of two states: installed on disk, or
 * available to download.
 *
 * Facts only — parameters, size, quantisation, release year, licence. No tiers,
 * rankings or quality claims: which model is better on a given Dataset is the
 * question VisionDiff exists to answer, and asserting it on a card would both
 * prejudge the result and go stale as models improve.
 */
export function ModelCard({
  model,
  onDelete,
  onDownload,
  isDownloading = false,
}: {
  model: Model;
  onDelete?: () => void;
  onDownload?: () => void;
  isDownloading?: boolean;
}) {
  return (
    <article
      className={`group relative flex flex-col gap-3 rounded-xl border bg-surface-1 p-4 transition-colors ${
        model.is_vision
          ? "border-surface-2 hover:border-[var(--color-accent-soft)]"
          : "border-surface-2/60 opacity-70 hover:opacity-100"
      } ${isDownloading ? "border-[var(--color-accent-soft)]" : ""}`}
    >
      <header className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          {/* The one thing on the card a reader is scanning for. Everything else
              here — the qualified key, the chips, the fields — qualifies it, so
              the name carries the largest type on the card rather than the same
              size as the labels underneath it. */}
          <h3 className="truncate text-base font-semibold text-ink-0" title={model.display_name}>
            {model.display_name}
          </h3>
          <p className="truncate font-mono text-[0.6875rem] text-ink-3" title={model.qualified_key}>
            {model.qualified_key}
          </p>
        </div>
        {model.is_loaded && (
          <span className="shrink-0 rounded-full bg-[var(--color-accent-soft)]/40 px-2 py-0.5 text-[0.625rem] font-medium text-[var(--color-accent)]">
            LOADED
          </span>
        )}
      </header>

      <div className="flex flex-wrap items-center gap-1.5">
        {model.is_vision ? (
          <Chip icon={Eye} tone="accent" label="Vision" />
        ) : (
          <Chip icon={EyeOff} tone="muted" label="Text only" />
        )}
        {model.supports_tools && <Chip icon={Wrench} tone="muted" label="Tools" />}
        {model.quantization && <Chip icon={Box} tone="muted" label={model.quantization} />}
        {model.released && <span className="text-[0.625rem] text-ink-3">{model.released}</span>}
      </div>

      <dl className="grid grid-cols-3 gap-2 text-[0.6875rem]">
        <Field label="Params" value={model.params || "—"} />
        <Field label={model.is_downloaded ? "Size" : "Download"} value={`${model.size_gb} GB`} />
        <Field
          label={model.is_downloaded ? "Max ctx" : "Licence"}
          value={
            model.is_downloaded
              ? formatContext(model.max_context_length)
              : model.license_name || "—"
          }
        />
      </dl>

      <div className="mt-auto flex items-center justify-between gap-2 pt-1">
        <FitBadge fit={model.fit} />

        {model.is_downloaded ? (
          <DeleteButton model={model} onDelete={onDelete} />
        ) : (
          <DownloadButton onDownload={onDownload} isDownloading={isDownloading} />
        )}
      </div>

      {model.is_downloaded && !model.is_vision && (
        <p className="text-[0.625rem] leading-tight text-ink-3">
          Not eligible for a Comparison — cannot accept images.
        </p>
      )}

      {isDownloading && (
        <div className="-mx-4 -mb-4 mt-1 overflow-hidden rounded-b-xl">
          {/* An indeterminate bar, not a fake percentage: LM Studio exposes no
              progress API on this build, and inventing a number would be a lie. */}
          <div className="h-1 w-full bg-surface-2">
            <div className="h-full w-1/3 animate-[slide_1.4s_ease-in-out_infinite] bg-[var(--color-accent)]" />
          </div>
          <p className="bg-surface-2/60 px-4 py-1.5 text-[0.625rem] text-ink-2">
            Downloading — see LM Studio for progress
          </p>
        </div>
      )}
    </article>
  );
}

/**
 * Locks itself the moment it is clicked.
 *
 * Previously this stayed live during a download, so the same model could be
 * queued repeatedly with no sign anything was happening.
 */
function DownloadButton({
  onDownload,
  isDownloading,
}: {
  onDownload?: () => void;
  isDownloading: boolean;
}) {
  if (isDownloading) {
    return (
      <span className="inline-flex cursor-not-allowed items-center gap-1.5 rounded-md bg-surface-2 px-2.5 py-1.5 text-xs font-medium text-ink-2">
        <Loader2 size="0.8125rem" className="animate-spin" />
        Downloading
      </span>
    );
  }

  return (
    <button
      onClick={onDownload}
      className="inline-flex items-center gap-1.5 rounded-md bg-[var(--color-accent-soft)]/40 px-2.5 py-1.5 text-xs font-medium text-[var(--color-accent)] hover:bg-[var(--color-accent-soft)]/60"
    >
      <Download size="0.8125rem" />
      Download
    </button>
  );
}

/**
 * Deletion is refused for models bundled with LM Studio itself. Disabling the
 * control with the reason on hover beats letting the click fail.
 */
function DeleteButton({ model, onDelete }: { model: Model; onDelete?: () => void }) {
  if (!model.is_deletable) {
    return (
      <span
        title={model.not_deletable_reason}
        className="inline-flex items-center gap-1 rounded-md px-2 py-1.5 text-[0.6875rem] text-ink-3"
      >
        <Lock size="0.75rem" />
        Protected
      </span>
    );
  }

  return (
    <div className="flex items-center gap-1">
      <span className="inline-flex items-center gap-1 text-[0.6875rem] text-ink-3">
        <Check size="0.75rem" />
        On disk
      </span>
      <button
        onClick={onDelete}
        title="Delete from disk"
        aria-label={`Delete ${model.display_name} from disk`}
        className="rounded-md p-1.5 text-ink-3 opacity-0 transition-opacity group-hover:opacity-100 hover:bg-[var(--color-regress-soft)]/30 hover:text-[var(--color-regress)] focus:opacity-100"
      >
        <Trash2 size="0.875rem" />
      </button>
    </div>
  );
}

function Chip({
  icon: Icon,
  label,
  tone,
}: {
  icon: typeof Eye;
  label: string;
  tone: "accent" | "muted";
}) {
  const classes =
    tone === "accent"
      ? "bg-[var(--color-accent-soft)]/30 text-[var(--color-accent)]"
      : "bg-surface-2 text-ink-2";
  return (
    <span
      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[0.625rem] ${classes}`}
    >
      <Icon size="0.6875rem" />
      {label}
    </span>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-ink-3">{label}</dt>
      <dd className="tnum truncate text-ink-1" title={value}>
        {value}
      </dd>
    </div>
  );
}

function formatContext(tokens: number): string {
  if (!tokens) return "—";
  if (tokens >= 1_000_000) return `${(tokens / 1_048_576).toFixed(0)}M`;
  if (tokens >= 1000) return `${Math.round(tokens / 1024)}K`;
  return String(tokens);
}
