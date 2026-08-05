import { useCallback, useEffect, useState } from "react";

/**
 * Hash-based routing.
 *
 * The URL is the single source of truth for "where am I", so a refresh lands you
 * back where you were instead of snapping to the default page. It also makes the
 * browser's back and forward buttons work, and makes a view linkable — none of
 * which is true when navigation lives in component state.
 *
 * Hand-rolled rather than pulling in a router: the whole surface is one page id,
 * one optional section and a handful of parameters, and a dependency would be
 * more code than this.
 *
 * Format: `#/models`, `#/models/available`,
 * `#/datasets/ocr-mini?difficulty=hard&page=3&sample=ocr-0042`
 *
 * **Location, not preference.** What is on screen goes in the URL; how you like
 * it arranged does not. A link to a sample should open that sample, and should
 * not also impose the sender's grid size on the recipient — see
 * `lib/preferences.ts`.
 */

export const PAGES = ["models", "datasets", "runs", "compare", "history"] as const;
export type Page = (typeof PAGES)[number];

export const MODEL_SECTIONS = ["installed", "available"] as const;
export type ModelSection = (typeof MODEL_SECTIONS)[number];

/**
 * Query parameter naming the route a detail view should return to.
 *
 * A run opened from History has to go back to History — with its filter, its
 * search and its page intact — not to the Runs tab, which is not where the
 * reader was. The origin cannot be inferred from the destination: `#/runs/<id>`
 * is reachable from two places and looks identical from both.
 *
 * The whole return hash is carried rather than a `from=history` flag, because a
 * flag can only get you back to the *page*, and the state worth preserving is
 * the filtered list. It round-trips a pasted link too, where the browser's own
 * back button has nothing to return to.
 */
export const RETURN_PARAM = "back";

export interface Route {
  page: Page;
  /** Page-specific sub-view. Validated by the consuming page, not here. */
  section: string;
  /** Query parameters after the path. Empty values are never stored. */
  params: Record<string, string>;
}

/** A patch over {@link Route.params}: `undefined` removes a key. */
export type ParamPatch = Record<string, string | undefined>;

export interface NavigateOptions {
  /**
   * Overwrite the current history entry instead of adding one.
   *
   * Used for changes within a view that should not each cost a press of the back
   * button — stepping through samples in the lightbox, for instance, where
   * pushing would bury the page you came from under twenty entries.
   */
  replace?: boolean;
}

const DEFAULT_ROUTE: Route = { page: "models", section: "", params: {} };

export function parseHash(hash: string): Route {
  const withoutPrefix = hash.replace(/^#\/?/, "");
  const queryStart = withoutPrefix.indexOf("?");
  const pathPart = queryStart === -1 ? withoutPrefix : withoutPrefix.slice(0, queryStart);
  const queryPart = queryStart === -1 ? "" : withoutPrefix.slice(queryStart + 1);

  const [rawPage, rawSection] = pathPart.split("/").map((part) => decodeURIComponent(part ?? ""));

  const page = PAGES.find((candidate) => candidate === rawPage);
  // An unknown page falls back to the default rather than rendering nothing —
  // a stale or hand-edited URL should never produce a blank screen.
  if (!page) return DEFAULT_ROUTE;

  const params: Record<string, string> = {};
  for (const [key, value] of new URLSearchParams(queryPart)) {
    if (value) params[key] = value;
  }

  return { page, section: rawSection || "", params };
}

export function buildHash({ page, section, params }: Route): string {
  const path = section ? `#/${page}/${section}` : `#/${page}`;

  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value) query.set(key, value);
  }
  // Sorted so the same state always produces the same string, and a no-op
  // navigation is detectable by string comparison.
  query.sort();

  const suffix = query.toString();
  return suffix ? `${path}?${suffix}` : path;
}

/** Where a detail view's back link should go, and what it should be called. */
export interface ReturnRoute {
  hash: string;
  label: string;
}

const PAGE_LABELS: Record<Page, string> = {
  models: "models",
  datasets: "datasets",
  runs: "runs",
  compare: "comparisons",
  history: "history",
};

/**
 * Read {@link RETURN_PARAM} off a route, if it names somewhere real.
 *
 * Validated rather than trusted: the value comes from the address bar, it is fed
 * straight back into `location.hash`, and anything not starting with `#/` is
 * discarded so the parameter cannot be used to send someone elsewhere.
 */
export function returnRoute(route: Route): ReturnRoute | undefined {
  const raw = route.params[RETURN_PARAM];
  if (!raw || !raw.startsWith("#/")) return undefined;

  const target = parseHash(raw);
  return { hash: raw, label: `Back to ${PAGE_LABELS[target.page]}` };
}

/** Jump to a hash built elsewhere. Used only by {@link returnRoute}'s consumers. */
export function goToHash(hash: string): void {
  window.location.hash = hash;
}

/** Read the current route and navigate, staying in sync with browser history. */
export function useRoute(): {
  route: Route;
  navigate: (
    next: Partial<Omit<Route, "params">> & { params?: ParamPatch },
    options?: NavigateOptions,
  ) => void;
} {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));

  useEffect(() => {
    const onHashChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Normalise an empty or malformed hash once on mount, so the address bar always
  // shows the view actually being rendered.
  useEffect(() => {
    const canonical = buildHash(parseHash(window.location.hash));
    if (window.location.hash !== canonical) {
      window.history.replaceState(null, "", canonical);
    }
  }, []);

  const navigate = useCallback(
    (
      next: Partial<Omit<Route, "params">> & { params?: ParamPatch },
      options: NavigateOptions = {},
    ) => {
      const current = parseHash(window.location.hash);

      // Changing page clears the section: a section is only meaningful within the
      // page that defines it.
      const nextPage = next.page ?? current.page;
      const pageChanged = next.page !== undefined && next.page !== current.page;
      const nextSection = pageChanged ? (next.section ?? "") : (next.section ?? current.section);
      const sectionChanged = nextSection !== current.section;

      // Parameters belong to the view that set them. Moving to another dataset
      // carrying `page=3&sample=ocr-0042` would ask for a sample that is not
      // there, so a move resets them unless the caller says otherwise.
      const base = pageChanged || sectionChanged ? {} : current.params;
      const merged: Record<string, string> = { ...base };
      for (const [key, value] of Object.entries(next.params ?? {})) {
        if (value) merged[key] = value;
        else delete merged[key];
      }

      const target: Route = { page: nextPage, section: nextSection, params: merged };
      const hash = buildHash(target);
      if (hash === window.location.hash) return;

      if (options.replace) {
        window.history.replaceState(null, "", hash);
        // replaceState fires no hashchange, so every other useRoute instance
        // would keep rendering the old state without this.
        window.dispatchEvent(new HashChangeEvent("hashchange"));
        return;
      }

      window.location.hash = hash;
      setRoute(target);
    },
    [],
  );

  return { route, navigate };
}
