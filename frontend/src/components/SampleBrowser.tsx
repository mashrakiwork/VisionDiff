import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Loader2 } from "lucide-react";
import { getSamples, sampleImageUrl, type Dataset, type DatasetSample } from "@/lib/api";
import { SampleLightbox } from "@/components/SampleLightbox";
import { useStoredNumber } from "@/lib/preferences";
import { useRoute } from "@/lib/routing";

/**
 * Narrowest tile worth rendering, in rem.
 *
 * The column choices are derived from this and the measured width rather than
 * being a hand-picked list: what fits legibly depends on the window and on the
 * reader's font size, and a fixed menu is wrong on both a laptop and an
 * ultrawide. Below roughly this width the image stops being something you can
 * judge, which is the entire purpose of the grid.
 */
const MIN_TILE_REM = 9;

/** Hard ceilings. Not layout advice — just the point past which nothing is gained. */
const MAX_COLUMNS = 12;
const MAX_ROWS = 40;

/** Matches `MAX_SAMPLES_PER_REQUEST` in `app/api/v1/datasets.py`. */
const MAX_SAMPLES_PER_PAGE = 1000;

/** Row counts offered, before filtering to the ones this Dataset can fill. */
const ROW_LADDER = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20] as const;

/** `rows = 0` means "however many it takes to show everything on one page". */
const ROWS_ALL = 0;

const DEFAULT_COLUMNS = 5;
const DEFAULT_ROWS = 6;

const DIFFICULTIES = ["", "easy", "medium", "hard"] as const;

/** Columns used before the container has been measured. */
const ASSUMED_MAX_COLUMNS = 6;

/**
 * Browse a Dataset's Samples with their Ground Truth visible.
 *
 * Showing the answer alongside the image is the point. A benchmark whose Ground
 * Truth cannot be inspected is asking to be trusted; one where every answer is a
 * click away can be checked, and the first thing a sceptical reviewer does is
 * look for a Sample that is wrong.
 *
 * The page holds exactly `columns × rows` Samples, and the grid is a fixed
 * column count rather than `auto-fill`. Auto-fill decides the column count from
 * the available width, so it disagreed with the page size and left the last row
 * of every page ragged — twelve tiles laid out five-wide is two full rows and a
 * stub, with the rest of the Dataset a page away.
 *
 * State is split by what it means. Which page, which filter and which Sample is
 * open are *location*: they live in the URL, so a refresh returns you to the same
 * screen, the back button works, and a Sample is linkable. The grid size is a
 * *preference*: it lives in localStorage, because it should survive a visit and
 * should not ride along in a link.
 */
export function SampleBrowser({ dataset }: { dataset: Dataset }) {
  // Read from the same hash the rest of the app uses, rather than threading four
  // more props through the page. Every useRoute instance re-reads on hashchange.
  const { route, navigate } = useRoute();

  const [storedColumns, setColumns] = useStoredNumber("samples.columns", DEFAULT_COLUMNS, {
    min: 1,
    max: MAX_COLUMNS,
  });
  const [rows, setRows] = useStoredNumber("samples.rows", DEFAULT_ROWS, {
    min: ROWS_ALL,
    max: MAX_ROWS,
  });

  const [gridRef, maxColumns] = useMaxColumns();
  // A preference of eight columns is still eight columns; it is just not shown
  // as eight in a window that cannot hold them legibly.
  const columns = Math.min(storedColumns, maxColumns);

  const showAll = rows === ROWS_ALL;
  const pageSize = showAll ? MAX_SAMPLES_PER_PAGE : columns * rows;

  // Unknown values are ignored rather than passed through. A hand-edited
  // `?difficulty=banana` would otherwise reach the API, match nothing, and
  // present an empty Dataset as though that were the truth.
  const rawDifficulty = route.params.difficulty ?? "";
  const difficulty = (DIFFICULTIES as readonly string[]).includes(rawDifficulty)
    ? rawDifficulty
    : "";

  // Human-facing and 1-based in the URL; zero-based everywhere below. Anything
  // that is not a positive integer reads as page one.
  const requestedPage = Math.max(0, Math.floor(Number(route.params.page)) - 1) || 0;
  const page = showAll ? 0 : requestedPage;

  const openSampleId = route.params.sample ?? "";

  const { data, isLoading, isFetching } = useQuery({
    queryKey: ["samples", dataset.slug, page, pageSize, difficulty],
    queryFn: () =>
      getSamples(dataset.slug, { offset: page * pageSize, limit: pageSize, difficulty }),
    placeholderData: (previous) => previous,
  });

  const total = data?.total ?? 0;
  const lastPage = Math.max(0, Math.ceil(total / pageSize) - 1);
  const samples = data?.samples ?? [];
  const openIndex = samples.findIndex((sample) => sample.sample_id === openSampleId);

  /**
   * Rewrite the address bar to the state actually on screen.
   *
   * A hand-edited URL is not an error to report, it is an input to interpret:
   * `page=9999` means the last page, `page=abc` and `page=-3` mean the first,
   * `difficulty=banana` means no filter, and a `sample` that is not on this page
   * means no sample. All of those already *render* correctly, because every
   * value is validated before it is used. This closes the last gap — leaving the
   * nonsense visible in the address bar, where the next copy-paste spreads it.
   *
   * Runs only once the data has settled: during a fetch there are no samples yet,
   * and stripping a legitimate deep link before its page arrives would be a bug
   * far worse than the one it is fixing.
   */
  useEffect(() => {
    if (!data || isFetching) return;

    const resolvedPage = Math.min(page, lastPage);
    const canonicalPage = resolvedPage === 0 ? undefined : String(resolvedPage + 1);
    const canonicalDifficulty = difficulty || undefined;
    const canonicalSample = openIndex >= 0 ? openSampleId : undefined;

    const alreadyCanonical =
      (route.params.page ?? undefined) === canonicalPage &&
      (route.params.difficulty ?? undefined) === canonicalDifficulty &&
      (route.params.sample ?? undefined) === canonicalSample;
    if (alreadyCanonical) return;

    navigate(
      {
        params: {
          page: canonicalPage,
          difficulty: canonicalDifficulty,
          sample: canonicalSample,
        },
      },
      { replace: true },
    );
  }, [
    data,
    isFetching,
    page,
    lastPage,
    difficulty,
    openIndex,
    openSampleId,
    route.params,
    navigate,
  ]);

  const goToPage = (next: number) =>
    navigate({ params: { page: next === 0 ? undefined : String(next + 1), sample: undefined } });

  /**
   * Whether this session opened the lightbox, as opposed to arriving with a
   * `sample` already in the URL.
   *
   * Opening pushes a history entry, so that the back button closes the
   * lightbox — which is what a full-screen overlay is expected to do. Closing
   * must therefore *pop* that entry rather than push another: pushing the
   * pre-open URL again would leave the open state sitting one step forward in
   * history, and a back press right after closing would reopen it.
   */
  const openedHere = useRef(false);

  const openSample = (sampleId: string) => {
    openedHere.current = true;
    navigate({ params: { sample: sampleId } });
  };

  const closeSample = () => {
    if (openedHere.current) {
      openedHere.current = false;
      window.history.back();
      return;
    }
    // Arrived by link: there is no entry of ours to pop, and sending the reader
    // back to wherever they came from is not "close".
    navigate({ params: { sample: undefined } }, { replace: true });
  };

  const resize = (next: { columns?: number; rows?: number }) => {
    if (next.columns !== undefined) setColumns(next.columns);
    if (next.rows !== undefined) setRows(next.rows);
    navigate({ params: { page: undefined, sample: undefined } }, { replace: true });
  };

  /**
   * The same prompt on every tile is noise, and on a single-task Dataset that is
   * every tile — `ocr-mini` asks the same question 120 times.
   *
   * Presentation only: the Samples are fetched, parsed and rendered exactly as
   * before, and every tile still carries its own prompt as a tooltip and in the
   * lightbox. Nothing downstream is told that this page is special.
   */
  const sharedPrompt =
    samples.length > 1 && samples.every((sample) => sample.prompt === samples[0].prompt)
      ? samples[0].prompt
      : "";

  return (
    <section className="space-y-[0.75rem]">
      <header className="flex flex-wrap items-center justify-between gap-[0.75rem]">
        <div className="flex items-center gap-[0.5rem]">
          <h2 className="text-sm font-semibold text-ink-0">Samples</h2>
          {isFetching && <Loader2 size="0.85rem" className="animate-spin text-ink-3" />}
        </div>

        <div className="flex flex-wrap items-center gap-[0.75rem]">
          <div className="flex items-center gap-[0.25rem]">
            {DIFFICULTIES.map((level) => (
              <button
                key={level || "all"}
                onClick={() =>
                  navigate({
                    params: { difficulty: level || undefined, page: undefined, sample: undefined },
                  })
                }
                className={`rounded-md px-[0.6rem] py-[0.25rem] text-xs capitalize transition-colors ${
                  difficulty === level
                    ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                    : "text-ink-2 hover:bg-surface-2"
                }`}
              >
                {level || "All"}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-[0.4rem] border-l border-surface-2 pl-[0.75rem]">
            <Picker
              label="Cols"
              value={columns}
              options={columnOptions(maxColumns)}
              onChange={(value) => resize({ columns: value })}
            />
            <Picker
              label="Rows"
              value={rows}
              options={rowOptions(rows, columns, total)}
              onChange={(value) => resize({ rows: value })}
            />
            <span className="tnum text-xs text-ink-3">
              {showAll ? `= all ${total}` : `= ${pageSize}/page`}
            </span>
          </div>
        </div>
      </header>

      {sharedPrompt && (
        <p className="rounded-md bg-surface-1 px-[0.75rem] py-[0.5rem] text-xs text-ink-2">
          <span className="text-ink-3">Every sample on this page asks: </span>
          {sharedPrompt}
        </p>
      )}

      {showAll && total > MAX_SAMPLES_PER_PAGE && (
        <p className="rounded-md border border-[var(--color-neutral-soft)] bg-[var(--color-neutral-soft)]/15 px-[0.75rem] py-[0.5rem] text-xs text-[var(--color-neutral)]">
          Showing the first {MAX_SAMPLES_PER_PAGE} of {total} samples. Beyond that, paging is the
          only way to keep the page usable.
        </p>
      )}

      <div ref={gridRef}>
        {isLoading && (
          <Grid columns={columns}>
            {Array.from({ length: Math.min(pageSize, columns * 4) }, (_, index) => (
              <div key={index} className="aspect-[3/4] animate-pulse rounded-lg bg-surface-1" />
            ))}
          </Grid>
        )}

        {data && samples.length === 0 && (
          <p className="rounded-lg border border-dashed border-surface-3 px-[1rem] py-[2rem] text-center text-sm text-ink-2">
            No samples match this filter.
          </p>
        )}

        {samples.length > 0 && (
          <Grid columns={columns}>
            {samples.map((sample) => (
              <SampleTile
                key={sample.sample_id}
                slug={dataset.slug}
                sample={sample}
                showPrompt={!sharedPrompt}
                onOpen={() => openSample(sample.sample_id)}
              />
            ))}
          </Grid>
        )}
      </div>

      {total > pageSize && (
        <nav className="flex items-center justify-between pt-[0.25rem]">
          <button
            onClick={() => goToPage(Math.max(0, page - 1))}
            disabled={page === 0}
            className="inline-flex items-center gap-[0.25rem] rounded-md bg-surface-2 px-[0.6rem] py-[0.4rem] text-xs text-ink-1 hover:bg-surface-3 disabled:opacity-40"
          >
            <ChevronLeft size="0.85rem" />
            Previous
          </button>
          <span className="tnum text-xs text-ink-3">
            {page * pageSize + 1}–{Math.min((page + 1) * pageSize, total)} of {total} · page{" "}
            {page + 1} of {lastPage + 1}
          </span>
          <button
            onClick={() => goToPage(Math.min(lastPage, page + 1))}
            disabled={page >= lastPage}
            className="inline-flex items-center gap-[0.25rem] rounded-md bg-surface-2 px-[0.6rem] py-[0.4rem] text-xs text-ink-1 hover:bg-surface-3 disabled:opacity-40"
          >
            Next
            <ChevronRight size="0.85rem" />
          </button>
        </nav>
      )}

      {openIndex >= 0 && (
        <SampleLightbox
          slug={dataset.slug}
          samples={samples}
          index={openIndex}
          // Replace rather than push: stepping through twenty images should not
          // bury the grid under twenty back-button presses.
          onIndexChange={(next) =>
            navigate({ params: { sample: samples[next]?.sample_id } }, { replace: true })
          }
          onClose={closeSample}
        />
      )}
    </section>
  );
}

/** Every column count that leaves tiles wide enough to read. */
function columnOptions(maxColumns: number): { value: number; label: string }[] {
  return Array.from({ length: maxColumns }, (_, index) => ({
    value: index + 1,
    label: String(index + 1),
  }));
}

/**
 * Row counts that this Dataset can actually fill, plus "All".
 *
 * Offering ten rows for a twelve-sample Dataset is offering nine identical empty
 * pages, so the ladder is cut where the Dataset runs out. The current value is
 * always included: carrying a preference to a smaller Dataset should not silently
 * blank the control.
 */
function rowOptions(
  current: number,
  columns: number,
  total: number,
): { value: number; label: string }[] {
  const useful = ROW_LADDER.filter((rows) => total === 0 || columns * rows < total);
  const values = [...new Set([...useful, current === ROWS_ALL ? ROW_LADDER[0] : current])]
    .filter((rows) => rows >= 1 && rows <= MAX_ROWS)
    .sort((a, b) => a - b);

  return [
    ...values.map((rows) => ({ value: rows, label: String(rows) })),
    { value: ROWS_ALL, label: "All" },
  ];
}

/**
 * Measure the grid and report how many columns fit at `MIN_TILE_REM` each.
 *
 * Read from the rendered element rather than from `window.innerWidth`: the grid
 * sits inside a sidebar layout with a max width, so the window says nothing
 * useful about the space it actually has. The rem is resolved from the document
 * so the answer respects the reader's font size.
 */
function useMaxColumns(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [maxColumns, setMaxColumns] = useState(ASSUMED_MAX_COLUMNS);

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;

    const measure = () => {
      const rootFontSize = Number.parseFloat(getComputedStyle(document.documentElement).fontSize);
      const tile = MIN_TILE_REM * (Number.isFinite(rootFontSize) ? rootFontSize : 16);
      const fits = Math.floor(element.clientWidth / tile);
      setMaxColumns(Math.max(1, Math.min(MAX_COLUMNS, fits)));
    };

    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, maxColumns];
}

/**
 * The column count is a runtime value, so it goes in an inline style.
 * Tailwind extracts class names by scanning source text — a class built from a
 * variable produces no CSS at all.
 */
function Grid({ columns, children }: { columns: number; children: React.ReactNode }) {
  return (
    <div
      className="grid gap-[0.75rem]"
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}
    >
      {children}
    </div>
  );
}

function SampleTile({
  slug,
  sample,
  showPrompt,
  onOpen,
}: {
  slug: string;
  sample: DatasetSample;
  showPrompt: boolean;
  onOpen: () => void;
}) {
  return (
    <button
      onClick={onOpen}
      title={sample.prompt}
      className="group flex flex-col overflow-hidden rounded-lg border border-surface-2 bg-surface-1 text-left transition-colors hover:border-[var(--color-accent-soft)]"
    >
      {/* An aspect ratio rather than a fixed height: fewer columns means wider
          cards, and the image should get the benefit of that space. */}
      <div className="flex aspect-[4/3] items-center justify-center overflow-hidden bg-surface-0">
        <img
          src={sampleImageUrl(slug, sample.images[0])}
          alt={sample.prompt}
          loading="lazy"
          className="max-h-full max-w-full object-contain transition-transform group-hover:scale-[1.02]"
        />
      </div>

      <div className="flex flex-1 flex-col gap-[0.4rem] p-[0.6rem]">
        <div className="flex items-center justify-between gap-[0.5rem]">
          <span className="truncate font-mono text-xs text-ink-3">{sample.sample_id}</span>
          {sample.difficulty && (
            <span className="shrink-0 rounded bg-surface-2 px-[0.35rem] py-[0.05rem] text-xs text-ink-2">
              {sample.difficulty}
            </span>
          )}
        </div>

        {showPrompt && (
          <p className="line-clamp-2 text-xs leading-snug text-ink-2">{sample.prompt}</p>
        )}

        <div className="mt-auto rounded-md bg-surface-0 px-[0.5rem] py-[0.35rem]">
          <p className="text-xs tracking-wide text-ink-3 uppercase">Ground truth</p>
          <p className="mt-[0.1rem] line-clamp-3 font-mono text-sm break-words whitespace-pre-wrap text-ink-0">
            {formatGroundTruth(sample.ground_truth)}
          </p>
        </div>
      </div>
    </button>
  );
}

function Picker({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: number;
  options: { value: number; label: string }[];
  onChange: (value: number) => void;
}) {
  return (
    <label className="flex items-center gap-[0.3rem] text-xs text-ink-3">
      {label}
      <select
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="tnum rounded-md border border-surface-3 bg-surface-0 px-[0.4rem] py-[0.2rem] text-ink-1 focus:border-[var(--color-accent)] focus:outline-none"
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function formatGroundTruth(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}
