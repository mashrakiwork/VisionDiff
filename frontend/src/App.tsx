import { Database, GitCompare, History, Layers } from "lucide-react";
import { HardwareBar } from "@/components/HardwareBar";
import { SetupBanner } from "@/components/SetupBanner";
import { ModelsPage } from "@/pages/ModelsPage";
import { useRoute, type Page } from "@/lib/routing";

const NAV: { id: Page; label: string; icon: typeof Layers; milestone?: string }[] = [
  { id: "models", label: "Models", icon: Layers },
  { id: "datasets", label: "Datasets", icon: Database, milestone: "M2" },
  { id: "compare", label: "Compare", icon: GitCompare, milestone: "M3" },
  { id: "history", label: "History", icon: History, milestone: "M4" },
];

export default function App() {
  const { route, navigate } = useRoute();

  return (
    <div className="flex h-full">
      <nav className="flex w-52 shrink-0 flex-col border-r border-surface-2 bg-surface-1">
        <div className="px-5 py-5">
          <h1 className="text-base font-semibold tracking-tight text-ink-0">
            Vision<span className="text-[var(--color-accent)]">Diff</span>
          </h1>
          <p className="mt-0.5 text-[11px] text-ink-3">Compare Vision AI Models</p>
        </div>

        <ul className="flex-1 space-y-0.5 px-2">
          {NAV.map(({ id, label, icon: Icon, milestone }) => {
            const disabled = Boolean(milestone);
            return (
              <li key={id}>
                <button
                  onClick={() => !disabled && navigate({ page: id })}
                  disabled={disabled}
                  className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors ${
                    route.page === id
                      ? "bg-[var(--color-accent-soft)]/35 text-ink-0"
                      : disabled
                        ? "cursor-not-allowed text-ink-3"
                        : "text-ink-1 hover:bg-surface-2"
                  }`}
                >
                  <Icon size={15} />
                  <span className="flex-1 text-left">{label}</span>
                  {milestone && (
                    <span className="rounded bg-surface-2 px-1 py-0.5 font-mono text-[9px] text-ink-3">
                      {milestone}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>

        <div className="px-5 py-4 text-[10px] text-ink-3">Local · sequential · reproducible</div>
      </nav>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[1400px] space-y-5 px-8 py-6">
          <HardwareBar />
          <SetupBanner />
          {route.page === "models" && (
            <ModelsPage
              section={route.section}
              onSectionChange={(section) => navigate({ section })}
            />
          )}
        </div>
      </main>
    </div>
  );
}
