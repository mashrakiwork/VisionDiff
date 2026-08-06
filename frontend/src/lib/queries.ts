import type { QueryClient } from "@tanstack/react-query";

/**
 * Every cached view of "what has been measured", invalidated together.
 *
 * Four screens read the same rows through four different queries: the Runs
 * page's tail, the Compare page's tail, the History timeline, and the demo
 * panel's *is a demo loaded?* check. Creating or deleting a run or a comparison
 * moves all four at once, and until this existed each of the six mutation sites
 * carried its own hand-written list of which to refresh.
 *
 * Every one of those lists was wrong in a different way. Deleting a run from the
 * Runs list refreshed only the Runs list, so History and Compare kept showing
 * it; deleting from History refreshed three of the four and left the demo panel
 * offering to remove data that was already gone. That last one is the version
 * somebody actually noticed, because the fix — alt-tab and back, which fires
 * TanStack Query's refetch-on-focus — is not a fix anybody should have to find.
 *
 * So the list lives here once. A new screen that reads measurements adds its key
 * to :const:`MEASUREMENT_KEYS` and every mutation already refreshes it, which is
 * the opposite of the arrangement that produced the bug.
 */
export const MEASUREMENT_KEYS = ["runs", "comparisons", "history", "demo"] as const;

/**
 * Call after anything that creates or removes a run or a comparison.
 *
 * Deliberately blunt: it refreshes all four rather than reasoning about which
 * changed. Working that out per call site is exactly the judgement that kept
 * being got wrong, and the queries are a page of rows from a local SQLite file —
 * the cost of an unnecessary refetch is nothing against the cost of a screen
 * that quietly disagrees with the database.
 */
export function invalidateMeasurements(queryClient: QueryClient): void {
  for (const key of MEASUREMENT_KEYS) {
    queryClient.invalidateQueries({ queryKey: [key] });
  }
}
