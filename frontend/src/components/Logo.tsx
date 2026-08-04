/**
 * The VisionDiff mark.
 *
 * One lens read two ways: the left half resolved, the right half still open —
 * a Baseline and a Candidate looking at the same image. Drawn inline rather than
 * loaded from `public/` so it inherits the theme tokens and stays crisp at any
 * size; `public/visiondiff-mark.svg` is the same shape with a dark plate behind
 * it, for the browser tab.
 */
export function Logo({ size = "1.375rem" }: { size?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      role="img"
      aria-label="VisionDiff"
      className="shrink-0"
    >
      <path
        d="M16 7.2A8.8 8.8 0 0 0 16 24.8Z"
        fill="var(--color-accent)"
        transform="translate(-1.3 0)"
      />
      <path
        d="M16 7.2A8.8 8.8 0 0 1 16 24.8"
        fill="none"
        stroke="var(--color-ink-3)"
        strokeWidth="2.6"
        strokeLinecap="round"
        transform="translate(1.3 0)"
      />
    </svg>
  );
}
