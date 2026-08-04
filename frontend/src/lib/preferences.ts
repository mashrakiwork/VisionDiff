import { useCallback, useState } from "react";

/**
 * Small, durable UI preferences.
 *
 * The counterpart to `lib/routing.ts`, and the line between them is what the
 * value *is*. The URL holds location — which dataset, which page, which sample —
 * because that is what a link should carry and what the back button should
 * restore. This holds preference: how many columns you like looking at. Putting
 * a preference in a link would impose your layout on whoever you sent it to;
 * putting it in component state would make you set it again every visit.
 */

const PREFIX = "visiondiff.";

export interface NumberRange {
  min: number;
  max: number;
}

/**
 * An integer remembered across sessions, constrained to a range.
 *
 * A range rather than a fixed list of allowed values: what the UI *offers* can
 * depend on the window width or the size of the dataset, and a preference should
 * survive being carried to a narrower window rather than silently resetting. The
 * range is the limit of what is meaningful at all.
 *
 * Stored values are validated on read, never trusted. localStorage outlives a
 * deploy, so yesterday's setting can be a value this build has no use for, and
 * `NaN` columns would render an empty page with no clue why.
 */
export function useStoredNumber(
  key: string,
  fallback: number,
  range: NumberRange,
): [number, (value: number) => void] {
  const storageKey = PREFIX + key;

  const isValid = (value: number) =>
    Number.isInteger(value) && value >= range.min && value <= range.max;

  const [value, setValue] = useState<number>(() => {
    const stored = readStorage(storageKey);
    const parsed = stored === null ? Number.NaN : Number(stored);
    return isValid(parsed) ? parsed : fallback;
  });

  const update = useCallback(
    (next: number) => {
      if (!(Number.isInteger(next) && next >= range.min && next <= range.max)) return;
      setValue(next);
      writeStorage(storageKey, String(next));
    },
    [storageKey, range.min, range.max],
  );

  return [value, update];
}

/**
 * Storage access is wrapped because it throws rather than returning null in a
 * browser with site data disabled, and a preference is never worth a blank page.
 */
function readStorage(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Preference not persisted; the session-local value still applies.
  }
}
