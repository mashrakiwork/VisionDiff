import { useQuery } from "@tanstack/react-query";
import { Cpu, HardDrive, MemoryStick, Zap } from "lucide-react";
import { getHardware } from "@/lib/api";

/**
 * Live hardware strip.
 *
 * Every capacity reads the same way — "N GB free / TOTAL" with a fill bar for the
 * used portion. Mixing "free" and "used" between rows made the numbers impossible
 * to scan and, worse, easy to misread: "80.3 / 95.1 GB" looks like 80 GB in use on
 * a machine that is nearly idle.
 *
 * Free is the right convention here because every one of these numbers exists to
 * answer the same question: will the next model fit?
 */
export function HardwareBar() {
  const { data, isLoading } = useQuery({
    queryKey: ["hardware"],
    queryFn: getHardware,
    refetchInterval: 4000,
  });

  if (isLoading || !data) {
    return <div className="h-16 animate-pulse rounded-lg bg-surface-1" />;
  }

  const gpu = data.gpus[0];

  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 rounded-lg border border-surface-2 bg-surface-1 px-4 py-3">
      {gpu ? (
        <Resource
          icon={Zap}
          label={gpu.name}
          help="GPU memory, read from NVML every few seconds. This is the number that decides whether a model runs entirely on the card or spills to system RAM — and it counts every process on the machine, not just LM Studio."
          freeGb={gpu.free_vram_gb}
          totalGb={gpu.total_vram_gb}
          emphasis
        />
      ) : (
        <div className="flex items-center gap-2 text-sm text-[var(--color-neutral)]">
          <Zap size="1rem" />
          <span>No NVIDIA GPU detected — {data.nvml_error || "CPU only"}</span>
        </div>
      )}

      <Resource
        icon={MemoryStick}
        label="RAM"
        help="System memory available, not merely unallocated — Windows counts reclaimable cache as available, which is why this can look higher than Task Manager's figure. A model too big for VRAM runs from here, far more slowly."
        freeGb={data.available_ram_gb}
        totalGb={data.total_ram_gb}
      />
      <Resource
        icon={HardDrive}
        label="Disk"
        help="Free space on the drive holding the LM Studio models directory. Checked before a download starts, since a vision model at Q4 is commonly 3–15 GB."
        freeGb={data.free_disk_gb}
        totalGb={data.total_disk_gb}
      />

      <div
        className="flex items-center gap-2 text-xs"
        title={`${data.cpu_name} · ${data.cpu_physical_cores} physical cores, ${data.cpu_logical_cores} logical. Used for any layers offloaded off the GPU, and for ffmpeg image normalisation.`}
      >
        <Cpu size="0.875rem" className="text-ink-3" />
        <span className="text-ink-2">{data.cpu_name.replace(/\s+\d+-Core Processor/, "")}</span>
        <span className="tnum text-ink-3">{data.cpu_physical_cores}c</span>
      </div>

      {gpu && (
        <span
          className="rounded bg-surface-2 px-2 py-1 font-mono text-[0.6875rem] text-ink-3"
          title={`CUDA compute capability ${gpu.compute_capability} and NVIDIA driver ${gpu.driver_version}. Both are recorded in every run's provenance, because a driver change can move throughput without anything in this app changing.`}
        >
          CUDA {gpu.compute_capability} · {gpu.driver_version}
        </span>
      )}
    </div>
  );
}

/**
 * One capacity readout, rendered as:
 *
 *     14.1 / 95.1 GB (15%)  free: 81.0 GB
 *
 * Used leads because it is what the fill bar shows, the percentage makes the bar
 * readable as a number, and free trails as the derived detail. Identical for
 * every resource — the previous mix of "free" on some rows and "used" on others
 * was impossible to scan.
 *
 * `emphasis` widens the GPU, the constraint that actually decides what can run.
 */
function Resource({
  icon: Icon,
  label,
  help,
  freeGb,
  totalGb,
  emphasis = false,
}: {
  icon: typeof Zap;
  label: string;
  help: string;
  freeGb: number;
  totalGb: number;
  emphasis?: boolean;
}) {
  const usedGb = Math.max(totalGb - freeGb, 0);
  const usedFraction = totalGb > 0 ? usedGb / totalGb : 0;
  const readout = `${formatGb(usedGb)} GB of ${formatGb(totalGb)} GB in use, ${formatGb(freeGb)} GB free.`;

  return (
    <div
      className={
        emphasis ? "flex min-w-[20.625rem] flex-1 items-center gap-3" : "min-w-[14.375rem]"
      }
    >
      {emphasis && <Icon size="1rem" className="shrink-0 text-[var(--color-accent)]" />}
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-3">
          <span
            className={`truncate ${
              emphasis
                ? "text-sm font-medium text-ink-0"
                : "flex items-center gap-1.5 text-xs text-ink-2"
            }`}
            title={`${label} — ${help}`}
          >
            {!emphasis && <Icon size="0.8125rem" className="shrink-0 text-ink-3" />}
            {label}
          </span>
          <span className="tnum shrink-0 text-xs text-ink-1" title={`${readout} ${help}`}>
            {formatGb(usedGb)} / {formatGb(totalGb)} GB
            <span className="text-ink-2"> ({Math.round(usedFraction * 100)}%)</span>
            <span className="text-ink-3"> free: {formatGb(freeGb)} GB</span>
          </span>
        </div>
        <div
          className={`${emphasis ? "mt-1.5 h-1.5" : "mt-1 h-1"} overflow-hidden rounded-full bg-surface-3`}
        >
          <div
            className={`h-full rounded-full transition-[width] duration-500 ${
              emphasis ? "bg-[var(--color-accent)]" : "bg-ink-3"
            }`}
            style={{ width: `${Math.min(usedFraction * 100, 100)}%` }}
          />
        </div>
      </div>
    </div>
  );
}

/** One decimal, dropped past 1000 GB where a tenth is noise. Unit added by caller. */
function formatGb(value: number): string {
  return value >= 1000 ? value.toFixed(0) : value.toFixed(1);
}
