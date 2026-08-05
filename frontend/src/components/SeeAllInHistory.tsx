import { ArrowRight, Search } from "lucide-react";
import type { HistoryKind } from "@/lib/api";

/**
 * The hand-off from a working page to the archive.
 *
 * The Runs and Compare pages exist to *start* work and watch it, so their lists
 * are a short tail — enough to see what just happened and to click back into it.
 * Browsing, searching and paging live in History, which is the only place that
 * does them and therefore the only place they have to be built.
 *
 * Shown whenever there is anything at all, not only when the tail overflows.
 * A control that appears once you happen to accumulate six runs is a control
 * nobody discovers, and the point is as much *"you can search this"* as
 * *"there are more"*.
 */
export function SeeAllInHistory({
  total,
  shown,
  kind,
  onOpen,
}: {
  total: number;
  /** How many the calling page is displaying, so the label can be honest. */
  shown: number;
  kind: HistoryKind;
  onOpen: (kind: HistoryKind) => void;
}) {
  if (total === 0) return null;

  const noun = kind === "comparison" ? "comparison" : "run";
  const label =
    total > shown
      ? `See all ${total} ${noun}s in History`
      : `Search ${total} ${noun}${total === 1 ? "" : "s"} in History`;

  return (
    <button
      onClick={() => onOpen(kind)}
      className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-ink-2 transition-colors hover:bg-surface-2 hover:text-[var(--color-accent)]"
    >
      <Search size="0.75rem" />
      {label}
      <ArrowRight size="0.75rem" />
    </button>
  );
}
