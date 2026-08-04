import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertCircle, Download, Eye, HardDrive, Loader2, PowerOff, RefreshCw } from "lucide-react";
import { ApiError, getModels, startDownload, unloadAll, type Model } from "@/lib/api";
import { ModelCard } from "@/components/ModelCard";
import { DeleteModelDialog } from "@/components/DeleteModelDialog";
import { ShowUnsupportedDialog } from "@/components/ShowUnsupportedDialog";
import { MODEL_SECTIONS, type ModelSection } from "@/lib/routing";

/**
 * The Model catalog.
 *
 * The two tabs have different filtering needs. "Available" is drawn from the
 * registry, whose entry criterion is vision capability — everything there is
 * eligible by construction, so a filter would be meaningless. "On disk" reflects
 * whatever LM Studio has, including models downloaded for entirely unrelated
 * work, so it filters to vision by default.
 *
 * The active tab is owned by the URL rather than by this component, so a refresh
 * returns to the tab you were on.
 */
export function ModelsPage({
  section,
  onSectionChange,
}: {
  section: string;
  onSectionChange: (section: ModelSection) => void;
}) {
  const tab: ModelSection =
    MODEL_SECTIONS.find((candidate) => candidate === section) ?? "installed";
  const setTab = onSectionChange;

  const [visionOnly, setVisionOnly] = useState(true);
  const [confirmingShowAll, setConfirmingShowAll] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<Model | null>(null);
  const [downloading, setDownloading] = useState<Set<string>>(new Set());
  const queryClient = useQueryClient();

  const { data, isLoading, error, isFetching, refetch } = useQuery({
    queryKey: ["models", visionOnly],
    queryFn: () => getModels({ visionOnly }),
    // While a download is in flight, poll so the card flips to "On disk" by
    // itself. LM Studio exposes no progress API, so appearance is the signal.
    refetchInterval: downloading.size > 0 ? 3000 : false,
  });

  // Clear the downloading flag once the Model shows up installed.
  useEffect(() => {
    if (!data || downloading.size === 0) return;
    const installedKeys = new Set(data.installed.map((m) => m.key));
    const stillGoing = [...downloading].filter((key) => !installedKeys.has(key));
    if (stillGoing.length !== downloading.size) {
      setDownloading(new Set(stillGoing));
      queryClient.invalidateQueries({ queryKey: ["hardware"] });
    }
  }, [data, downloading, queryClient]);

  const unload = useMutation({
    mutationFn: unloadAll,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      queryClient.invalidateQueries({ queryKey: ["hardware"] });
    },
  });

  const download = useMutation({
    mutationFn: (model: Model) => startDownload(model.key, model.size_bytes),
    onMutate: (model) => setDownloading((prev) => new Set(prev).add(model.key)),
    onError: (_error, model) =>
      setDownloading((prev) => {
        const next = new Set(prev);
        next.delete(model.key);
        return next;
      }),
  });

  const models = data ? (tab === "installed" ? data.installed : data.available) : [];
  const hiddenTextOnly =
    data && tab === "installed" && visionOnly ? data.installed_count - data.installed.length : 0;

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-lg font-semibold text-ink-0">Models</h1>
          <p className="mt-0.5 text-sm text-ink-2">
            {data
              ? `${data.vision_count} vision ${
                  data.vision_count === 1 ? "model" : "models"
                } on disk, ${data.available.length} more available to download.`
              : "Reading the LM Studio catalog…"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {tab === "installed" && (
            <button
              onClick={() => (visionOnly ? setConfirmingShowAll(true) : setVisionOnly(true))}
              className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-sm transition-colors ${
                visionOnly
                  ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                  : "bg-surface-2 text-ink-1 hover:bg-surface-3"
              }`}
            >
              <Eye size="0.875rem" />
              Vision only
            </button>
          )}
          <button
            onClick={() => unload.mutate()}
            disabled={unload.isPending}
            title="Unload every resident model, freeing VRAM"
            className="inline-flex items-center gap-2 rounded-md bg-surface-2 px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-3 disabled:opacity-50"
          >
            {unload.isPending ? (
              <Loader2 size="0.875rem" className="animate-spin" />
            ) : (
              <PowerOff size="0.875rem" />
            )}
            Unload all
          </button>
          <button
            onClick={() => refetch()}
            className="rounded-md bg-surface-2 p-1.5 text-ink-1 hover:bg-surface-3"
            title="Refresh"
          >
            <RefreshCw size="0.875rem" className={isFetching ? "animate-spin" : ""} />
          </button>
        </div>
      </header>

      <div className="flex gap-1 border-b border-surface-2">
        <TabButton active={tab === "installed"} onClick={() => setTab("installed")}>
          <HardDrive size="0.875rem" />
          On disk
          {data && <Count>{data.installed.length}</Count>}
        </TabButton>
        <TabButton active={tab === "available"} onClick={() => setTab("available")}>
          <Download size="0.875rem" />
          Available to download
          {data && <Count>{data.available.length}</Count>}
        </TabButton>
      </div>

      {data?.degraded && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 px-3 py-2 text-xs text-[var(--color-neutral)]">
          <AlertCircle size="0.875rem" />
          Catalog read from the <code className="font-mono">lms</code> CLI because the LM Studio
          server was unreachable. Vision detection is still accurate; load state is not.
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/15 px-4 py-3 text-sm">
          <p className="font-medium text-[var(--color-regress)]">
            {error instanceof ApiError ? error.message : "Could not load the model catalog."}
          </p>
          {error instanceof ApiError && error.remedy && (
            <p className="mt-1 text-xs text-ink-2">→ {error.remedy}</p>
          )}
        </div>
      )}

      {download.error && (
        <div className="rounded-lg border border-[var(--color-regress-soft)] bg-[var(--color-regress-soft)]/15 px-4 py-3 text-sm text-[var(--color-regress)]">
          {download.error instanceof ApiError
            ? `${download.error.message}${download.error.remedy ? ` — ${download.error.remedy}` : ""}`
            : "Download failed."}
        </div>
      )}

      {tab === "installed" && hiddenTextOnly > 0 && (
        <p className="text-xs text-ink-3">
          {hiddenTextOnly} text-only {hiddenTextOnly === 1 ? "model is" : "models are"} hidden.
        </p>
      )}

      {isLoading && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(17.5rem,1fr))] gap-3">
          {[0, 1, 2, 3].map((index) => (
            <div key={index} className="h-48 animate-pulse rounded-xl bg-surface-1" />
          ))}
        </div>
      )}

      {data && models.length === 0 && (
        <div className="rounded-xl border border-dashed border-surface-3 px-6 py-12 text-center">
          <p className="text-sm text-ink-1">
            {tab === "installed"
              ? "No vision models on disk yet."
              : "Every model in the registry is already downloaded."}
          </p>
          {tab === "installed" && (
            <button
              onClick={() => setTab("available")}
              className="mt-2 text-xs text-[var(--color-accent)] hover:underline"
            >
              Browse models to download →
            </button>
          )}
        </div>
      )}

      {models.length > 0 && (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(17.5rem,1fr))] gap-3">
          {[...models]
            .sort((a, b) => Number(b.is_vision) - Number(a.is_vision))
            .map((model) => (
              <ModelCard
                key={model.qualified_key}
                model={model}
                isDownloading={downloading.has(model.key)}
                onDelete={() => setPendingDelete(model)}
                onDownload={() => download.mutate(model)}
              />
            ))}
        </div>
      )}

      {tab === "available" && (
        <p className="pt-1 text-xs text-ink-3">
          Anything not listed can still be fetched with{" "}
          <code className="font-mono text-ink-2">lms get &lt;key&gt;</code> — this is a starting
          point, not a limit.
        </p>
      )}

      {confirmingShowAll && (
        <ShowUnsupportedDialog
          onCancel={() => setConfirmingShowAll(false)}
          onConfirm={() => {
            setVisionOnly(false);
            setConfirmingShowAll(false);
          }}
        />
      )}

      {pendingDelete && (
        <DeleteModelDialog model={pendingDelete} onClose={() => setPendingDelete(null)} />
      )}
    </div>
  );
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      className={`-mb-px inline-flex items-center gap-2 border-b-2 px-3 py-2 text-sm transition-colors ${
        active
          ? "border-[var(--color-accent)] text-ink-0"
          : "border-transparent text-ink-2 hover:text-ink-1"
      }`}
    >
      {children}
    </button>
  );
}

function Count({ children }: { children: React.ReactNode }) {
  return (
    <span className="tnum rounded bg-surface-2 px-1.5 py-0.5 text-[0.625rem] text-ink-2">
      {children}
    </span>
  );
}
