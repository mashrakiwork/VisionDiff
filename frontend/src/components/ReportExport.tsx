import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Braces,
  Check,
  Cloud,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Loader2,
  Table2,
} from "lucide-react";
import {
  ApiError,
  getPublications,
  publishReport,
  reportUrl,
  type Comparison,
  type Publication,
} from "@/lib/api";

/**
 * Taking the verdict out of the app.
 *
 * A conclusion that only exists inside a running server is not something anyone
 * can act on, so a finished comparison exports three ways. Plain links, not
 * fetches: the browser already knows how to open a document and how to save a
 * download, and routing a few megabytes of embedded thumbnails through `fetch`
 * into a blob would buy nothing but a second copy in memory.
 *
 * Each format is here because it answers a different question, and the labels
 * say which rather than making the reader guess from a file extension.
 */
export function ReportExport({ comparison }: { comparison: Comparison }) {
  return (
    <section className="rounded-xl border border-surface-2 bg-surface-1 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-medium text-ink-1">Export</h2>
        <p className="text-[0.6875rem] text-ink-3">
          Rendered from the stored rows each time, so it always matches what is on screen
        </p>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        <a
          href={reportUrl(comparison.id, "html")}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--color-accent)] px-3 py-2 text-sm font-medium text-surface-0 transition-opacity hover:opacity-90"
        >
          <ExternalLink size="0.875rem" />
          Open report
        </a>

        <ExportLink
          href={reportUrl(comparison.id, "html", true)}
          icon={FileText}
          label="HTML"
          hint="One self-contained file: inlined styles, embedded thumbnails, no network calls. Opens anywhere, and prints to PDF from the browser."
        />
        <ExportLink
          href={reportUrl(comparison.id, "json")}
          icon={Braces}
          label="JSON"
          hint="The whole document as structured data — verdict, interval, matrix, both scorecards and every sample with both raw outputs in full."
        />
        <ExportLink
          href={reportUrl(comparison.id, "csv")}
          icon={Table2}
          label="CSV"
          hint="One row per sample, both answers side by side. For a pivot table, which is how you find out what the candidate broke and what it said instead."
        />
      </div>

      <p className="mt-3 max-w-3xl text-[0.6875rem] leading-relaxed text-ink-3">
        <span className="text-ink-2">For a PDF, open the report and press Save as PDF</span> — it
        carries print styles, so the browser produces a properly paginated document with nothing
        split across a page break. No PDF engine is bundled on purpose: a second rendering path
        would be a second place for these numbers to disagree with each other.
      </p>
      <p className="mt-2 max-w-3xl text-[0.6875rem] leading-relaxed text-ink-3">
        The HTML report reaches nothing over the network — no stylesheet, no font, no image. It is
        meant to still render on a machine that has never seen this dataset, years from now, with
        this app not running. Thumbnails are downscaled and the samples the two models disagreed on
        are embedded first, so a large dataset never produces a file that will not open.
      </p>

      <PublishPanel comparison={comparison} />
    </section>
  );
}

/**
 * Publishing to object storage. Simulated, and it says so.
 *
 * The point of the simulation is the *shape*: a versioned object key, an ETag
 * that really is the MD5 of the body, and a presigned URL that really does
 * expire. Everything a real S3 put returns, computed the way S3 computes it,
 * written to `artifacts/cloud/` instead of to a bucket.
 *
 * What it deliberately does not do is fake a progress bar or a transfer rate.
 * The work is a render plus a local write, both of which finish when they finish;
 * a percentage nobody measured would be theatre in a tool whose whole argument is
 * that it does not manufacture numbers.
 */
function PublishPanel({ comparison }: { comparison: Comparison }) {
  const queryClient = useQueryClient();
  const key = ["publications", comparison.id];

  const publications = useQuery({ queryKey: key, queryFn: () => getPublications(comparison.id) });
  const publish = useMutation({
    mutationFn: () => publishReport(comparison.id, "html"),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: key }),
  });

  const rows = publications.data?.publications ?? [];

  return (
    <div className="mt-4 border-t border-surface-2 pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="flex items-center gap-2 text-sm font-medium text-ink-1">
          Publish
          <span className="rounded border border-[var(--color-neutral)] px-1 py-px text-[0.5625rem] font-semibold tracking-wide text-[var(--color-neutral)] uppercase">
            Simulated
          </span>
        </h3>
        <button
          onClick={() => publish.mutate()}
          disabled={publish.isPending}
          className="inline-flex items-center gap-2 rounded-lg bg-surface-2 px-3 py-2 text-sm text-ink-1 transition-colors hover:bg-surface-3 disabled:opacity-50"
        >
          {publish.isPending ? (
            <Loader2 size="0.875rem" className="animate-spin" />
          ) : (
            <Cloud size="0.875rem" />
          )}
          {publish.isPending ? "Rendering and uploading…" : "Upload to cloud"}
        </button>
      </div>

      <p className="mt-2 max-w-3xl text-[0.6875rem] leading-relaxed text-ink-3">
        Writes the HTML report to <code className="font-mono">artifacts/cloud/</code> under a
        versioned object key, and hands back what a real put hands back: an ETag that is the MD5 of
        the bytes, and a presigned URL that genuinely expires after fifteen minutes. No cloud
        account is involved and nothing leaves this machine — the point is the shape, so that
        swapping in <code className="font-mono">boto3</code> is an adapter rather than a redesign.
        Each upload takes the next version instead of overwriting the last, so a link already shared
        keeps pointing at the bytes it pointed at.
      </p>

      {publish.error && (
        <p className="mt-2 rounded-lg bg-[var(--color-regress-soft)]/20 px-3 py-2 text-xs text-[var(--color-regress)]">
          {publish.error instanceof ApiError ? publish.error.message : "Could not publish."}
        </p>
      )}

      {rows.length > 0 && (
        <ul className="mt-3 space-y-2">
          {rows.map((row) => (
            <PublicationRow key={row.id} publication={row} />
          ))}
        </ul>
      )}
    </div>
  );
}

function PublicationRow({ publication }: { publication: Publication }) {
  const [copied, setCopied] = useState(false);
  // Absolute, because the value is meant to be pasted somewhere else. Built
  // from the origin the browser is already on rather than from a configured
  // host, which behind the dev proxy would be the wrong one.
  const absolute = `${window.location.origin}${publication.url}`;

  return (
    <li className="rounded-lg border border-surface-2 bg-surface-0/40 px-3 py-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <code className="font-mono text-[0.6875rem] break-all text-ink-1">{publication.uri}</code>
        <span className="tnum shrink-0 text-[0.625rem] text-ink-3">
          v{publication.version} · {(publication.size_bytes / 1024).toFixed(0)} KB
        </span>
      </div>
      <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[0.625rem] text-ink-3">
        <span className="font-mono">ETag {publication.etag}</span>
        <a
          href={publication.url}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1 text-[var(--color-accent)] hover:underline"
        >
          <ExternalLink size="0.625rem" />
          Open presigned URL
        </a>
        <button
          onClick={() => {
            void navigator.clipboard.writeText(absolute);
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          }}
          className="inline-flex items-center gap-1 hover:text-ink-1"
        >
          {copied ? <Check size="0.625rem" /> : <Copy size="0.625rem" />}
          {copied ? "Copied" : "Copy URL"}
        </button>
        <span>expires 15 min after it is generated</span>
      </div>
    </li>
  );
}

function ExportLink({
  href,
  icon: Icon,
  label,
  hint,
}: {
  href: string;
  icon: typeof FileText;
  label: string;
  hint: string;
}) {
  return (
    <a
      href={href}
      // `download` alone is not enough: the backend sets Content-Disposition,
      // which is what actually names the file. This is the affordance — the
      // browser shows a save cursor rather than a navigation.
      download
      title={hint}
      className="inline-flex items-center gap-2 rounded-lg bg-surface-2 px-3 py-2 text-sm text-ink-1 transition-colors hover:bg-surface-3"
    >
      <Download size="0.8125rem" className="text-ink-3" />
      <Icon size="0.875rem" />
      {label}
    </a>
  );
}
