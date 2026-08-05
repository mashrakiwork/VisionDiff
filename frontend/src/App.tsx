import { Database, GitCompare, History, Layers, PlayCircle } from "lucide-react";
import { HardwareBar } from "@/components/HardwareBar";
import { Logo } from "@/components/Logo";
import { SetupBanner } from "@/components/SetupBanner";
import { ComparePage } from "@/pages/ComparePage";
import { DatasetsPage } from "@/pages/DatasetsPage";
import { HistoryPage } from "@/pages/HistoryPage";
import type { HistoryKind } from "@/lib/api";
import { ModelsPage } from "@/pages/ModelsPage";
import { RunsPage } from "@/pages/RunsPage";
import {
  buildHash,
  goToHash,
  RETURN_PARAM,
  returnRoute,
  useRoute,
  type Page,
  type ReturnRoute,
} from "@/lib/routing";

const NAV: { id: Page; label: string; icon: typeof Layers; milestone?: string }[] = [
  { id: "models", label: "Models", icon: Layers },
  { id: "datasets", label: "Datasets", icon: Database },
  { id: "runs", label: "Runs", icon: PlayCircle },
  { id: "compare", label: "Compare", icon: GitCompare },
  { id: "history", label: "History", icon: History },
];

export default function App() {
  const { route, navigate } = useRoute();

  // Where a detail view's back link goes. Undefined on the pages' own lists,
  // where "all runs" is already the right answer.
  const back: ReturnRoute | undefined = returnRoute(route);
  const backLink = back && { label: back.label, onClick: () => goToHash(back.hash) };

  /** Open a run or a comparison, remembering the list it was opened from. */
  const openFromArchive = (page: Page, id: string) =>
    navigate({ page, section: id, params: { [RETURN_PARAM]: buildHash(route) } });

  /** Hand off from a working page to the archive, pre-filtered to its own kind. */
  const openHistory = (kind: HistoryKind) =>
    navigate({ page: "history", section: "", params: { kind: kind === "all" ? undefined : kind } });

  return (
    <div className="flex h-full">
      <nav className="flex w-52 shrink-0 flex-col border-r border-surface-2 bg-surface-1">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <Logo size="1.625rem" />
          <div>
            <h1 className="text-base font-semibold tracking-tight text-ink-0">
              Vision<span className="text-[var(--color-accent)]">Diff</span>
            </h1>
            <p className="mt-0.5 text-[0.6875rem] text-ink-3">Compare Vision AI Models</p>
          </div>
        </div>

        <ul className="flex-1 space-y-0.5 px-2">
          {NAV.map(({ id, label, icon: Icon, milestone }) => {
            const disabled = Boolean(milestone);
            return (
              <li key={id}>
                <button
                  // An explicit empty section, so a nav item always lands on the
                  // root of its section. Without it, clicking "Datasets" while
                  // reading one dataset kept the section and appeared to do
                  // nothing — the one press guaranteed to get you out was the
                  // one press that did not work.
                  onClick={() => !disabled && navigate({ page: id, section: "" })}
                  disabled={disabled}
                  className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-sm transition-colors ${
                    route.page === id
                      ? "bg-[var(--color-accent-soft)]/35 text-ink-0"
                      : disabled
                        ? "cursor-not-allowed text-ink-3"
                        : "text-ink-1 hover:bg-surface-2"
                  }`}
                >
                  <Icon size="0.9375rem" />
                  <span className="flex-1 text-left">{label}</span>
                  {milestone && (
                    <span className="rounded bg-surface-2 px-1 py-0.5 font-mono text-[0.5625rem] text-ink-3">
                      {milestone}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>

        <div className="px-5 py-4 text-[0.625rem] text-ink-3">
          Local · sequential · reproducible
        </div>
      </nav>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[87.5rem] space-y-5 px-8 py-6">
          <HardwareBar />
          <SetupBanner />
          {route.page === "models" && (
            <ModelsPage
              section={route.section}
              onSectionChange={(section) => navigate({ section })}
            />
          )}
          {route.page === "datasets" && (
            <DatasetsPage
              section={route.section}
              onSectionChange={(section) => navigate({ section })}
            />
          )}
          {route.page === "runs" && (
            <RunsPage
              section={route.section}
              onSectionChange={(section) => navigate({ section })}
              backLink={backLink}
              onOpenHistory={openHistory}
            />
          )}
          {route.page === "compare" && (
            <ComparePage
              section={route.section}
              onSectionChange={(section) => navigate({ section })}
              backLink={backLink}
              onOpenHistory={openHistory}
            />
          )}
          {route.page === "history" && (
            <HistoryPage
              params={route.params}
              onParamsChange={(params) => navigate({ params })}
              // The archive links out to the page that owns each thing rather
              // than rendering a second copy of a report or a run console, and
              // hands over the route to come back to.
              onOpen={openFromArchive}
            />
          )}
        </div>
      </main>
    </div>
  );
}
