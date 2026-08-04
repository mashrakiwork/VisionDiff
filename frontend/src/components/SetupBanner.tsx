import { useQuery } from "@tanstack/react-query";
import { AlertCircle, CheckCircle2 } from "lucide-react";
import { getReadiness } from "@/lib/api";

/**
 * Dependency status.
 *
 * Renders each failing dependency's `remedy` verbatim from the backend. A missing
 * LM Studio should read as "start it with `lms server start`", never as a stack
 * trace — the setup experience is part of what this project is demonstrating.
 */
export function SetupBanner() {
  const { data } = useQuery({
    queryKey: ["readiness"],
    queryFn: getReadiness,
    refetchInterval: 8000,
  });

  if (!data) return null;

  const failing = data.dependencies.filter((d) => !d.ok);
  if (failing.length === 0) {
    return (
      <div className="flex items-center gap-2 rounded-lg border border-[var(--color-improve-soft)] bg-[var(--color-improve-soft)]/15 px-3 py-2 text-xs text-[var(--color-improve)]">
        <CheckCircle2 size="0.875rem" />
        <span>All dependencies ready</span>
        <span className="text-ink-3">· {data.dependencies.map((d) => d.name).join(" · ")}</span>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 px-4 py-3">
      <div className="mb-2 flex items-center gap-2 text-sm font-medium text-[var(--color-neutral)]">
        <AlertCircle size="0.9375rem" />
        <span>
          {failing.length} {failing.length === 1 ? "dependency needs" : "dependencies need"}{" "}
          attention
        </span>
      </div>
      <ul className="space-y-1.5">
        {failing.map((dep) => (
          <li key={dep.name} className="text-xs">
            <span className="font-mono text-ink-0">{dep.name}</span>
            <span className="text-ink-3"> — {dep.detail}</span>
            {dep.remedy && <div className="mt-0.5 pl-3 text-ink-2">→ {dep.remedy}</div>}
          </li>
        ))}
      </ul>
    </div>
  );
}
