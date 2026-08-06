import { useEffect, useState } from "react";
import { useDialog } from "@/lib/useDialog";
import { useQuery } from "@tanstack/react-query";
import {
  CheckCircle2,
  ChevronUp,
  CornerDownLeft,
  Folder,
  HardDrive,
  Loader2,
  X,
} from "lucide-react";
import { ApiError, browseDirectories, type DirectoryEntry } from "@/lib/api";

/**
 * Pick a folder on this machine.
 *
 * Not the browser's own picker, because the browser's own picker cannot do this.
 * `<input type="file" webkitdirectory>` and `showDirectoryPicker()` both hand
 * back file handles and a bare folder name — never an absolute path — since a
 * web page has no business learning where things sit on the machine viewing it.
 * The import API takes a path on disk, so neither can fill the field. The
 * listing therefore comes from the backend, which is running on that same
 * machine and already reads and deletes files on it.
 *
 * The path bar at the top is editable, and that is not a fallback for the
 * clicking — it is often the faster half. Pasting from Explorer's address bar
 * beats descending five levels, and a network share may not be reachable from a
 * drive letter at all. **Choose** takes whatever that box says, so typing and
 * clicking end the same way rather than one of them silently winning.
 *
 * Browsing does not commit to anything: **Choose** only fills the path field,
 * and **Check** still has to read every row before an import is offered. So a
 * folder is selectable whether or not it looks right, and the green tick is a
 * hint rather than a gate — a directory the picker refused to offer would be one
 * nobody could get an error message about.
 */
export function DirectoryPicker({
  initialPath,
  onChoose,
  onClose,
}: {
  initialPath: string;
  onChoose: (path: string) => void;
  onClose: () => void;
}) {
  // Where the listing is, and what the address bar says. Two states because they
  // legitimately disagree while someone is typing — the list must not reload on
  // every keystroke, and a half-typed path is not a location.
  const [path, setPath] = useState(initialPath);
  const [draft, setDraft] = useState(initialPath);

  const listing = useQuery({
    queryKey: ["directories", path],
    queryFn: () => browseDirectories(path),
    // A folder that cannot be opened is answered by staying put and saying so,
    // not by retrying a permission that will not change.
    retry: false,
  });

  const data = listing.data;
  // The resolved path from the response rather than the typed one: `~` and a
  // trailing slash both come back normalised.
  const here = data?.path ?? path;

  // Clicking a folder has to move the address bar with it, or the two would
  // describe different places. Keyed on the resolved path so it fires once per
  // arrival rather than on every render, and so typing is never overwritten
  // mid-word — the query only re-runs when a path is committed.
  useEffect(() => {
    if (data?.path) setDraft(data.path);
  }, [data?.path]);

  const navigate = (target: string) => {
    const trimmed = target.trim();
    if (trimmed) setPath(trimmed);
  };

  const dialog = useDialog<HTMLDivElement>(onClose);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex h-[32rem] w-full max-w-2xl flex-col rounded-xl border border-surface-3 bg-surface-1 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vd-directory-picker-title"
      >
        <header className="space-y-2.5 border-b border-surface-2 px-5 py-4">
          <div className="flex items-start justify-between gap-3">
            <h2 id="vd-directory-picker-title" className="text-sm font-semibold text-ink-0">
              Choose a folder
            </h2>
            <button
              onClick={onClose}
              aria-label="Close the folder picker"
              className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink-0"
            >
              <X size="1rem" />
            </button>
          </div>

          {/* An address bar, not a caption. Pasting a path from Explorer is the
              fastest way to reach anything deep, and a network share may not be
              reachable by clicking down from a drive letter at all. Enter — or
              Go — moves the listing; Choose takes whatever this box says, which
              is the one rule that makes typing and clicking behave alike. */}
          <form
            className="flex items-center gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              navigate(draft);
            }}
          >
            <input
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="Paste or type a path, then press Enter"
              spellCheck={false}
              aria-label="Folder path"
              className="min-w-0 flex-1 rounded-md border border-surface-3 bg-surface-0 px-2.5 py-1.5 font-mono text-xs text-ink-0 placeholder:text-ink-3 focus:border-[var(--color-accent)] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!draft.trim() || draft.trim() === here}
              title="Open this path"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-surface-2 px-2.5 py-1.5 text-xs text-ink-1 hover:bg-surface-3 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <CornerDownLeft size="0.75rem" />
              Go
            </button>
          </form>
        </header>

        {/* Roots first, then up. Getting out of a deep path is the move a folder
            picker makes hardest, so both are one click from anywhere. */}
        <div className="flex flex-wrap items-center gap-1.5 border-b border-surface-2 px-5 py-2.5">
          {data?.roots.map((root) => (
            <button
              key={root.path}
              onClick={() => navigate(root.path)}
              className="inline-flex items-center gap-1.5 rounded-md bg-surface-2 px-2 py-1 text-[0.6875rem] text-ink-1 hover:bg-surface-3"
            >
              <HardDrive size="0.6875rem" />
              {root.name}
            </button>
          ))}
          <button
            onClick={() => data?.parent && navigate(data.parent)}
            disabled={!data?.parent}
            title="Up one level"
            className="ml-auto inline-flex items-center gap-1.5 rounded-md bg-surface-2 px-2 py-1 text-[0.6875rem] text-ink-1 hover:bg-surface-3 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ChevronUp size="0.6875rem" />
            Up
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
          {listing.isPending && (
            <p className="flex items-center gap-2 px-3 py-3 text-xs text-ink-2">
              <Loader2 size="0.875rem" className="animate-spin" />
              Reading…
            </p>
          )}

          {listing.error && (
            <p className="px-3 py-3 text-xs text-[var(--color-regress)]">
              {listing.error instanceof ApiError
                ? `${listing.error.message}${listing.error.remedy ? ` — ${listing.error.remedy}` : ""}`
                : "Could not read that folder."}
            </p>
          )}

          {data?.entries.length === 0 && (
            <p className="px-3 py-3 text-xs text-ink-3">
              No subfolders here. This one can still be chosen.
            </p>
          )}

          {data?.entries.map((entry) => (
            <Row key={entry.path} entry={entry} onOpen={navigate} />
          ))}

          {data?.truncated && (
            <p className="px-3 py-2 text-[0.6875rem] text-ink-3">
              Only the first entries are shown. Paste the path above if what you want is not here.
            </p>
          )}
        </div>

        <footer className="flex items-center justify-between gap-3 border-t border-surface-2 px-5 py-3">
          <p className="text-[0.6875rem] text-ink-3">
            <CheckCircle2 size="0.6875rem" className="mr-1 inline text-[var(--color-improve)]" />
            marks a folder holding <code className="font-mono">images/</code> and a ground-truth
            file. Check still validates every row.
          </p>
          <div className="flex shrink-0 gap-2">
            <button
              onClick={onClose}
              className="rounded-md px-3 py-1.5 text-sm text-ink-1 hover:bg-surface-2"
            >
              Cancel
            </button>
            <button
              onClick={() => onChoose(draft.trim() || here)}
              disabled={!draft.trim() && !here}
              className="rounded-md bg-[var(--color-accent)] px-3 py-1.5 text-sm font-medium text-surface-0 hover:opacity-90 disabled:opacity-40"
            >
              Choose this folder
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}

/**
 * One folder. Single click opens it; the footer button chooses wherever you are.
 *
 * A row that both navigated and selected would make every step towards a folder
 * also a decision about it, which is how a picker ends up choosing the parent of
 * what someone wanted.
 */
function Row({ entry, onOpen }: { entry: DirectoryEntry; onOpen: (path: string) => void }) {
  return (
    <button
      onClick={() => onOpen(entry.path)}
      className="flex w-full items-center gap-2 rounded-md px-3 py-1.5 text-left text-xs text-ink-1 hover:bg-surface-2"
    >
      <Folder size="0.8125rem" className="shrink-0 text-ink-3" />
      <span className="min-w-0 flex-1 truncate">{entry.name}</span>
      {entry.looks_importable && (
        <CheckCircle2
          size="0.8125rem"
          className="shrink-0 text-[var(--color-improve)]"
          aria-label="Looks importable"
        />
      )}
    </button>
  );
}
