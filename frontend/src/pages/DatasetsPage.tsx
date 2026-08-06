import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  ArrowLeft,
  ExternalLink,
  FolderInput,
  Layers,
  RefreshCw,
  Scale,
} from "lucide-react";
import {
  ApiError,
  getDatasets,
  syncDatasets,
  TASK_TYPE_LABELS,
  type Dataset,
  type TaskType,
} from "@/lib/api";
import { DatasetCard } from "@/components/DatasetCard";
import { DatasetSettingsDialog } from "@/components/DatasetSettingsDialog";
import { ImportDatasetPanel } from "@/components/ImportDatasetPanel";
import { SampleBrowser } from "@/components/SampleBrowser";

/**
 * The Dataset gallery, one Dataset's detail, and the import panel.
 *
 * Which of the three is showing lives in the URL — `#/datasets`,
 * `#/datasets/ocr-mini`, `#/datasets/import` — so a refresh keeps you where you
 * were and a specific Dataset is linkable.
 */
export function DatasetsPage({
  section,
  onSectionChange,
}: {
  section: string;
  onSectionChange: (section: string) => void;
}) {
  const queryClient = useQueryClient();

  const { data, isLoading, error } = useQuery({
    queryKey: ["datasets"],
    queryFn: getDatasets,
  });

  const resync = useMutation({
    mutationFn: syncDatasets,
    onSuccess: (result) => queryClient.setQueryData(["datasets"], result),
  });

  const selected = data?.datasets.find((dataset) => dataset.slug === section);

  // Which dataset the settings dialog is open over, by slug. Deliberately not in
  // the URL: a modal that reopens on refresh is a modal you cannot get out of by
  // reloading, and unlike the sample lightbox there is nothing here worth
  // linking to.
  const [editing, setEditing] = useState("");
  const editable = data?.datasets.find((dataset) => dataset.slug === editing);

  if (section === "import") {
    return (
      <div className="space-y-5">
        <BackLink label="All datasets" onClick={() => onSectionChange("")} />
        <ImportDatasetPanel onImported={(slug) => onSectionChange(slug)} />
      </div>
    );
  }

  if (selected) {
    return (
      <div className="space-y-5">
        <BackLink label="All datasets" onClick={() => onSectionChange("")} />
        <DatasetDetail dataset={selected} />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-ink-0">Datasets</h1>
          <p className="mt-0.5 text-sm text-ink-2">
            {data
              ? `${data.datasets.length} ${
                  data.datasets.length === 1 ? "dataset" : "datasets"
                }, ${data.total_samples} samples with ground truth.`
              : "Reading the datasets directory…"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => onSectionChange("import")}
            className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3"
          >
            <FolderInput size="0.875rem" />
            Import
          </button>
          <button
            onClick={() => resync.mutate()}
            title="Re-read the datasets directory"
            className="rounded-md bg-surface-2 p-1.5 text-ink-1 hover:bg-surface-3"
          >
            <RefreshCw size="0.875rem" className={resync.isPending ? "animate-spin" : ""} />
          </button>
        </div>
      </header>

      {error && (
        <div className="rounded-lg border border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/15 px-4 py-3 text-sm">
          <p className="font-medium text-[var(--color-regress)]">
            {error instanceof ApiError ? error.message : "Could not read the datasets directory."}
          </p>
          {error instanceof ApiError && error.remedy && (
            <p className="mt-1 text-xs text-ink-2">→ {error.remedy}</p>
          )}
        </div>
      )}

      {/* A dataset that fails validation is shown as a failure, not hidden. One
          that silently never appears is a support ticket. */}
      {data && Object.entries(data.rejected).length > 0 && (
        <div className="space-y-1 rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 px-4 py-3">
          <p className="flex items-center gap-2 text-xs font-medium text-[var(--color-neutral)]">
            <AlertCircle size="0.875rem" />
            {Object.keys(data.rejected).length} directory could not be loaded
          </p>
          {Object.entries(data.rejected).map(([directory, reason]) => (
            <p key={directory} className="text-[0.6875rem] text-ink-2">
              <span className="font-mono text-ink-1">{directory}</span> — {reason}
            </p>
          ))}
        </div>
      )}

      {isLoading && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(17.5rem,1fr))] gap-3">
          {[0, 1, 2, 3].map((index) => (
            <div key={index} className="h-80 animate-pulse rounded-xl bg-surface-1" />
          ))}
        </div>
      )}

      {data && data.datasets.length === 0 && (
        <div className="rounded-xl border border-dashed border-surface-3 px-6 py-12 text-center">
          <p className="text-sm text-ink-1">No datasets on disk.</p>
          <p className="mt-1 text-xs text-ink-3">
            Generate the bundled ones with{" "}
            <code className="font-mono text-ink-2">
              uv run python -m app.scripts.generate_datasets
            </code>
            , or import your own.
          </p>
        </div>
      )}

      {data && data.datasets.length > 0 && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(17.5rem,1fr))] gap-3">
          {data.datasets.map((dataset) => (
            <DatasetCard
              key={dataset.slug}
              dataset={dataset}
              onOpen={() => onSectionChange(dataset.slug)}
              onEdit={dataset.is_editable ? () => setEditing(dataset.slug) : undefined}
            />
          ))}
        </div>
      )}

      <p className="pt-1 text-xs text-ink-3">
        Every bundled dataset is generated in-repo from a fixed seed and is MIT-licensed — nothing
        is redistributed, and ground truth is exact by construction rather than annotated. Those are
        labelled <span className="text-ink-2">Default</span> and cannot be edited or deleted: a run
        over one is comparable with a run taken on another machine, which only holds while they are
        identical everywhere.
      </p>

      {editable && (
        <DatasetSettingsDialog
          dataset={editable}
          onClose={() => setEditing("")}
          onDeleted={() => setEditing("")}
        />
      )}
    </div>
  );
}

function DatasetDetail({ dataset }: { dataset: Dataset }) {
  return (
    <div className="space-y-5">
      <header className="space-y-3">
        <div>
          <h1 className="text-lg font-semibold text-ink-0">{dataset.name}</h1>
          <p className="font-mono text-xs text-ink-3">
            {dataset.slug}@{dataset.version}
          </p>
        </div>
        <p className="max-w-3xl text-sm leading-relaxed text-ink-2">{dataset.description}</p>

        <div className="flex flex-wrap gap-2">
          {dataset.task_types.map((task) => (
            <span
              key={task}
              className="rounded bg-[var(--color-accent-soft)]/30 px-2 py-0.5 text-[0.6875rem] text-[var(--color-accent)]"
            >
              {TASK_TYPE_LABELS[task as TaskType] ?? task}
            </span>
          ))}
        </div>
      </header>

      {/* No content hash here either. It is verified on every load and feeds every
          Run Fingerprint, but it is identity for machines — the place a reader
          wants it is the Comparison Report's provenance block, next to the
          numbers it authenticates. */}
      <dl className="grid gap-3 rounded-xl border border-surface-2 bg-surface-1 p-4 sm:grid-cols-3">
        <Stat icon={Layers} label="Samples" value={String(dataset.sample_count)} />
        <Stat
          icon={Scale}
          label="Licence"
          value={dataset.license_name}
          href={dataset.license_url}
        />
        <Stat
          icon={FolderInput}
          label="Origin"
          value={dataset.is_builtin ? "Generated in-repo" : "Imported"}
        />
      </dl>

      {dataset.attribution && <p className="text-xs text-ink-3">{dataset.attribution}</p>}

      <SampleBrowser dataset={dataset} />
    </div>
  );
}

function Stat({
  icon: Icon,
  label,
  value,
  href,
  title,
  mono = false,
}: {
  icon: typeof Layers;
  label: string;
  value: string;
  href?: string;
  title?: string;
  mono?: boolean;
}) {
  return (
    <div className="min-w-0">
      <dt className="flex items-center gap-1.5 text-[0.6875rem] text-ink-3">
        <Icon size="0.75rem" />
        {label}
      </dt>
      <dd
        className={`truncate text-sm text-ink-0 ${mono ? "font-mono text-xs" : ""}`}
        title={title}
      >
        {href ? (
          <a
            href={href}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 hover:text-[var(--color-accent)]"
          >
            {value}
            <ExternalLink size="0.6875rem" />
          </a>
        ) : (
          value
        )}
      </dd>
    </div>
  );
}

/**
 * Sized as a real control rather than a caption.
 *
 * Getting back out of a detail view is one of the two things anyone does on this
 * screen, and it was rendered at the same weight as a footnote.
 */
function BackLink({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="inline-flex items-center gap-[0.45rem] rounded-lg border border-surface-2 bg-surface-1 px-[0.9rem] py-[0.5rem] text-sm font-medium text-ink-1 transition-colors hover:border-surface-3 hover:bg-surface-2 hover:text-ink-0"
    >
      <ArrowLeft size="1.05rem" />
      {label}
    </button>
  );
}
