import { AlertTriangle, CheckCircle2, HelpCircle, XCircle } from "lucide-react";
import type { FitEstimate, FitVerdict } from "@/lib/api";

/**
 * Hardware feasibility badge.
 *
 * Every verdict carries an icon and a word as well as a colour: a red/green pair
 * alone would be unreadable for a meaningful share of viewers, and this badge is
 * the control that stops someone starting a six-hour Run by accident.
 */

const STYLES: Record<FitVerdict, { ring: string; text: string; bg: string; label: string }> = {
  green: {
    ring: "ring-[var(--color-improve-soft)]",
    text: "text-[var(--color-improve)]",
    bg: "bg-[var(--color-improve-soft)]/25",
    label: "Fits",
  },
  amber: {
    ring: "ring-[var(--color-neutral-soft)]",
    text: "text-[var(--color-neutral)]",
    bg: "bg-[var(--color-neutral-soft)]/25",
    label: "Tight",
  },
  red: {
    ring: "ring-[var(--color-regress-soft)]",
    text: "text-[var(--color-regress)]",
    bg: "bg-[var(--color-regress-soft)]/25",
    label: "Too big",
  },
  unknown: {
    ring: "ring-surface-3",
    text: "text-ink-3",
    bg: "bg-surface-2",
    label: "Unknown",
  },
};

const ICONS: Record<FitVerdict, typeof CheckCircle2> = {
  green: CheckCircle2,
  amber: AlertTriangle,
  red: XCircle,
  unknown: HelpCircle,
};

/**
 * AMBER covers two materially different situations, and collapsing them into one
 * word is misleading: a model that fits with slim headroom is nearly fine, while
 * one spilling 50 GB to system RAM is effectively unusable for a benchmark sweep.
 */
function labelFor(fit: FitEstimate): string {
  if (fit.verdict !== "amber") return STYLES[fit.verdict].label;
  return fit.fits_in_vram ? "Tight" : "CPU offload";
}

export function FitBadge({ fit }: { fit: FitEstimate | null }) {
  if (!fit) return null;
  const style = STYLES[fit.verdict];
  const Icon = ICONS[fit.verdict];
  const suffix = fit.estimated_slowdown ? `\n\n${fit.estimated_slowdown}` : "";

  return (
    <div
      title={`${fit.detail}${suffix}\n\nEstimate source: ${fit.source} (confidence ${fit.confidence})`}
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 ${style.bg} ${style.text} ${style.ring}`}
    >
      <Icon size="0.8125rem" strokeWidth={2.5} />
      <span>{labelFor(fit)}</span>
      <span className="text-ink-3">·</span>
      <span className="tnum font-normal opacity-80">{fit.required_vram_gb} GB</span>
    </div>
  );
}
