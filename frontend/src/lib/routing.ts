import { useCallback, useEffect, useState } from "react";

/**
 * Hash-based routing.
 *
 * The URL is the single source of truth for "where am I", so a refresh lands you
 * back where you were instead of snapping to the default page. It also makes the
 * browser's back and forward buttons work, and makes a view linkable — none of
 * which is true when navigation lives in component state.
 *
 * Hand-rolled rather than pulling in a router: the whole surface is one page id
 * plus one optional section, and a dependency would be more code than this.
 *
 * Format: `#/models`, `#/models/available`
 */

export const PAGES = ["models", "datasets", "compare", "history"] as const;
export type Page = (typeof PAGES)[number];

export const MODEL_SECTIONS = ["installed", "available"] as const;
export type ModelSection = (typeof MODEL_SECTIONS)[number];

export interface Route {
  page: Page;
  /** Page-specific sub-view. Validated by the consuming page, not here. */
  section: string;
}

const DEFAULT_ROUTE: Route = { page: "models", section: "" };

export function parseHash(hash: string): Route {
  const [rawPage, rawSection] = hash
    .replace(/^#\/?/, "")
    .split("/")
    .map((part) => decodeURIComponent(part ?? ""));

  const page = PAGES.find((candidate) => candidate === rawPage);
  // An unknown page falls back to the default rather than rendering nothing —
  // a stale or hand-edited URL should never produce a blank screen.
  if (!page) return DEFAULT_ROUTE;

  return { page, section: rawSection || "" };
}

export function buildHash({ page, section }: Route): string {
  return section ? `#/${page}/${section}` : `#/${page}`;
}

/** Read the current route and navigate, staying in sync with browser history. */
export function useRoute(): {
  route: Route;
  navigate: (next: Partial<Route>) => void;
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

  const navigate = useCallback((next: Partial<Route>) => {
    const current = parseHash(window.location.hash);
    // Changing page clears the section: a section is only meaningful within the
    // page that defines it.
    const merged: Route = {
      page: next.page ?? current.page,
      section:
        next.page && next.page !== current.page
          ? (next.section ?? "")
          : (next.section ?? current.section),
    };

    const hash = buildHash(merged);
    if (hash === window.location.hash) return;

    window.location.hash = hash;
    setRoute(merged);
  }, []);

  return { route, navigate };
}
