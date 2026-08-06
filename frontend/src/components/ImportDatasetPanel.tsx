import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  FolderInput,
  FolderOpen,
  Loader2,
  ShieldCheck,
} from "lucide-react";
import { ApiError, importDataset, validateImport, type ImportReport } from "@/lib/api";
import { DirectoryPicker } from "./DirectoryPicker";

/**
 * Import a directory of your own images and Ground Truth.
 *
 * Two steps, never one. "Check" writes nothing and reports every bad row at
 * once; only then does "Import" appear. Validating on the way in — rather than
 * discovering a malformed answer halfway through a Run — is the difference
 * between a five-second fix and forty minutes of wasted GPU time.
 *
 * The input is a path on this machine, not an upload. VisionDiff is a local tool
 * that already reads and deletes models from disk; asking someone to zip a
 * folder to hand it to a server running on their own laptop would be theatre.
 */
export function ImportDatasetPanel({ onImported }: { onImported: (slug: string) => void }) {
  const [path, setPath] = useState("");
  const [slug, setSlug] = useState("");
  const [name, setName] = useState("");
  const [licenseName, setLicenseName] = useState("");
  const [report, setReport] = useState<ImportReport | null>(null);
  const [browsing, setBrowsing] = useState(false);
  const queryClient = useQueryClient();

  const body = () => ({
    path: path.trim(),
    slug: slug.trim(),
    name: name.trim(),
    license_name: licenseName.trim() || "unknown",
  });

  const check = useMutation({
    mutationFn: () => validateImport(body()),
    onSuccess: setReport,
    onError: () => setReport(null),
  });

  const runImport = useMutation({
    mutationFn: () => importDataset(body()),
    onSuccess: (result) => {
      setReport(result);
      queryClient.invalidateQueries({ queryKey: ["datasets"] });
      onImported(result.slug);
    },
  });

  const busy = check.isPending || runImport.isPending;
  const canCheck = path.trim().length > 0 && slug.trim().length > 0 && !busy;
  const error = check.error ?? runImport.error;

  return (
    <div className="space-y-4 rounded-xl border border-surface-2 bg-surface-1 p-5">
      <header>
        <h2 className="flex items-center gap-2 text-sm font-semibold text-ink-0">
          <FolderInput size="0.9375rem" />
          Import your own dataset
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-ink-2">
          Point at a directory containing <code className="font-mono text-ink-1">images/</code> and{" "}
          <code className="font-mono text-ink-1">ground_truth.jsonl</code> — one JSON object per
          line, with a <code className="font-mono text-ink-1">task_type</code>,{" "}
          <code className="font-mono text-ink-1">prompt</code>,{" "}
          <code className="font-mono text-ink-1">image</code> and{" "}
          <code className="font-mono text-ink-1">ground_truth</code>. Images are copied in, so the
          dataset cannot change underneath a recorded Run.
        </p>
      </header>

      <div className="grid gap-3 sm:grid-cols-2">
        {/* Typing a path stays available beside the picker rather than being
            replaced by it: pasting one from Explorer's address bar is faster
            than clicking down to it, and a network share may not be reachable
            from where the picker starts. */}
        <div className="flex items-end gap-2 sm:col-span-2">
          {/* `grow`, not `span`: inside a flex row a block label sizes to its
              content, which left the longest field on the form the shortest one
              on screen. A path is the widest thing anyone types here. */}
          <Field
            label="Directory"
            value={path}
            onChange={setPath}
            placeholder="C:\\data\\my-benchmark"
            mono
            grow
          />
          <button
            type="button"
            onClick={() => setBrowsing(true)}
            className="inline-flex shrink-0 items-center gap-2 rounded-md bg-surface-2 px-3 py-[0.4375rem] text-sm text-ink-1 hover:bg-surface-3"
          >
            <FolderOpen size="0.875rem" />
            Browse
          </button>
        </div>
        <Field label="Slug" value={slug} onChange={setSlug} placeholder="my-benchmark-mini" mono />
        <Field label="Name" value={name} onChange={setName} placeholder="My Benchmark" />
        <Field
          label="Licence"
          value={licenseName}
          onChange={setLicenseName}
          placeholder="CC-BY-4.0"
        />
      </div>

      <div className="flex items-center gap-2">
        <button
          onClick={() => check.mutate()}
          disabled={!canCheck}
          className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3 disabled:opacity-40"
        >
          {check.isPending ? (
            <Loader2 size="0.875rem" className="animate-spin" />
          ) : (
            <ShieldCheck size="0.875rem" />
          )}
          Check
        </button>

        {report?.ok && !report.imported && (
          <button
            onClick={() => runImport.mutate()}
            disabled={busy}
            className="inline-flex items-center gap-2 rounded-md bg-[var(--color-accent-soft)]/40 px-3 py-1.5 text-sm font-medium text-[var(--color-accent)] hover:bg-[var(--color-accent-soft)]/60 disabled:opacity-40"
          >
            {runImport.isPending ? (
              <Loader2 size="0.875rem" className="animate-spin" />
            ) : (
              <FolderInput size="0.875rem" />
            )}
            Import {report.valid_samples} samples
          </button>
        )}
      </div>

      {error && (
        <Notice tone="regress">
          {error instanceof ApiError
            ? `${error.message}${error.remedy ? ` — ${error.remedy}` : ""}`
            : "Import failed."}
        </Notice>
      )}

      {report && <Report report={report} />}

      {browsing && (
        <DirectoryPicker
          initialPath={path.trim()}
          onChoose={(chosen) => {
            setPath(chosen);
            // A new folder makes the previous report describe a different
            // directory, and a stale green tick above a changed path is how
            // someone imports the wrong thing.
            setReport(null);
            // Only when nothing has been typed: overwriting a slug someone
            // chose deliberately would be worse than leaving a blank.
            setSlug((current) => current || suggestSlug(chosen));
            setBrowsing(false);
          }}
          onClose={() => setBrowsing(false)}
        />
      )}
    </div>
  );
}

/**
 * A slug from the folder's own name — lowercased, punctuation collapsed.
 *
 * The slug becomes a directory name and part of every URL that mentions the
 * dataset, so it is restricted to the manifest's alphabet. Only ever a starting
 * point: the field stays editable and this never overwrites a typed value.
 */
function suggestSlug(directory: string): string {
  // Both separators: the app is developed on Windows and the paths it is handed
  // are backslashed, but the same field takes a POSIX path on any other machine.
  const leaf = directory.split(/[\\/]/).filter(Boolean).pop() ?? "";
  return leaf
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 128);
}

function Report({ report }: { report: ImportReport }) {
  if (report.imported) {
    return (
      <Notice tone="improve">
        <CheckCircle2 size="0.875rem" className="shrink-0" />
        Imported <span className="font-mono">{report.slug}</span> — {report.valid_samples} samples,{" "}
        {report.total_image_mb} MB of images copied in.
      </Notice>
    );
  }

  return (
    <div className="space-y-2">
      {report.ok ? (
        <Notice tone="improve">
          <CheckCircle2 size="0.875rem" className="shrink-0" />
          {report.valid_samples} samples validated ({report.task_types.join(", ")}),{" "}
          {report.total_image_mb} MB of images. Nothing has been written yet.
        </Notice>
      ) : (
        <Notice tone="regress">
          <AlertTriangle size="0.875rem" className="shrink-0" />
          {report.error_count} {report.error_count === 1 ? "row is" : "rows are"} invalid.{" "}
          {report.valid_samples} would import. Nothing has been written.
        </Notice>
      )}

      {report.warnings.map((warning) => (
        <Notice key={warning} tone="neutral">
          {warning}
        </Notice>
      ))}

      {report.errors.length > 0 && (
        <ul className="max-h-56 space-y-1 overflow-y-auto rounded-md bg-surface-0 p-3">
          {report.errors.map((row) => (
            <li
              key={`${row.line}-${row.message}`}
              className="font-mono text-[0.6875rem] text-ink-2"
            >
              <span className="text-[var(--color-regress)]">line {row.line}</span> — {row.message}
            </li>
          ))}
          {report.error_count > report.errors.length && (
            <li className="pt-1 text-[0.6875rem] text-ink-3">
              …and {report.error_count - report.errors.length} more.
            </li>
          )}
        </ul>
      )}
    </div>
  );
}

function Field({
  label,
  value,
  onChange,
  placeholder,
  mono = false,
  span = false,
  grow = false,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  mono?: boolean;
  /** Full width of the form grid. */
  span?: boolean;
  /** Takes the free space of a flex row. `min-w-0` so a long value truncates
   *  rather than pushing whatever sits beside it off the edge. */
  grow?: boolean;
}) {
  return (
    <label
      className={`block text-xs ${span ? "sm:col-span-2" : ""} ${grow ? "min-w-0 flex-1" : ""}`}
    >
      <span className="text-ink-3">{label}</span>
      <input
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        spellCheck={false}
        className={`mt-1 w-full rounded-md border border-surface-3 bg-surface-0 px-2.5 py-1.5 text-ink-0 placeholder:text-ink-3 focus:border-[var(--color-accent)] focus:outline-none ${
          mono ? "font-mono" : ""
        }`}
      />
    </label>
  );
}

/**
 * Tone classes are written out in full rather than interpolated.
 * Tailwind extracts class names by scanning the source as text, so a name built
 * at runtime produces no CSS at all — the element simply renders unstyled.
 */
const NOTICE_TONES = {
  improve:
    "border-[var(--color-improve-soft)] bg-[var(--color-improve-soft)]/15 text-[var(--color-improve)]",
  regress:
    "border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/15 text-[var(--color-regress)]",
  neutral:
    "border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 text-[var(--color-neutral)]",
} as const;

function Notice({
  tone,
  children,
}: {
  tone: keyof typeof NOTICE_TONES;
  children: React.ReactNode;
}) {
  return (
    <p
      className={`flex items-start gap-2 rounded-lg border px-3 py-2 text-xs leading-relaxed ${NOTICE_TONES[tone]}`}
    >
      {children}
    </p>
  );
}
