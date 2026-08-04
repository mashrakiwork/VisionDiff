import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, CheckCircle2, CircleSlash, Loader2, XCircle } from "lucide-react";
import { subscribeToRun, type RunEvent, type RunStatus } from "@/lib/api";

/**
 * Live progress for one Run.
 *
 * Driven by SSE rather than polling: a run emits an event every second or two,
 * and a poll interval fast enough to feel live would hammer the API while a
 * slower one would lag behind the thing it is describing.
 *
 * The backend replays history on connect, so this fills in correctly whether it
 * mounts the instant a run starts or on a refresh forty samples in.
 */

/**
 * The phases a Run moves through, in order, for the stepper.
 *
 * Each carries what actually happens in it. The stepper is the first thing anyone
 * watches during a run, and "Warm-up" or "Preflight" mean nothing on their own —
 * the useful information is what the step is protecting against.
 */
const PHASES: { key: string; label: string; help: string }[] = [
  {
    key: "preflight",
    label: "Preflight",
    help: "Re-reads the dataset from disk and checks its content hash still matches, confirms ffmpeg is present, and confirms the model is downloaded and vision-capable. All cheap, and all worth doing before spending GPU time.",
  },
  {
    key: "loading",
    label: "Load model",
    help: "Unloads everything resident first, then loads this model alone at the run's context length. Only one model is ever in memory, so latency measures the model rather than memory pressure.",
  },
  {
    key: "warming_up",
    label: "Warm-up",
    help: "One inference that is thrown away. A freshly loaded model's first token pays for CUDA graph capture and vision-tower setup, which would otherwise land on sample 0. It uses a prompt unlike any sample's so it cannot prime the prompt cache.",
  },
  {
    key: "inferring",
    label: "Inference",
    help: "Every sample in dataset order, scored as it lands. Each result is committed immediately, so a crash keeps the answers already paid for.",
  },
  {
    key: "unloading",
    label: "Unload",
    help: "Frees the VRAM before any aggregation, so the card is available the moment the last answer arrives rather than after the arithmetic. Runs even when a run is cancelled or fails.",
  },
  {
    key: "scoring",
    label: "Score",
    help: "Aggregates the per-sample scores into the scorecard: means, pass counts, and the breakdowns by task type and difficulty band.",
  },
];

/**
 * How close to the bottom still counts as "following the tail", in pixels.
 * Roughly two lines, so nudging the wheel does not detach the log.
 */
const STICK_TO_BOTTOM_PX = 24;

export interface RunProgress {
  phase: string;
  done: number;
  total: number;
  passed: number;
  failed: number;
  errored: number;
  terminal: RunStatus | null;
}

export function RunConsole({
  runId,
  onProgress,
  onFinished,
}: {
  runId: string;
  onProgress?: (progress: RunProgress) => void;
  onFinished?: () => void;
}) {
  const [events, setEvents] = useState<RunEvent[]>([]);
  const logRef = useRef<HTMLDivElement>(null);
  // Held in a ref so the effect below never re-subscribes when the callback
  // identity changes — a re-subscribe would replay the whole history again.
  const callbacks = useRef({ onProgress, onFinished });
  callbacks.current = { onProgress, onFinished };

  useEffect(() => {
    setEvents([]);
    return subscribeToRun(runId, (event) => {
      setEvents((previous) => {
        // Replay and live delivery can overlap on a reconnect; sequence numbers
        // make the stream idempotent.
        if (previous.some((existing) => existing.seq === event.seq)) return previous;
        return [...previous, event];
      });
      if (["completed", "failed", "cancelled"].includes(event.type)) {
        callbacks.current.onFinished?.();
      }
    });
  }, [runId]);

  const progress = useMemo(() => summarise(events), [events]);

  useEffect(() => {
    callbacks.current.onProgress?.(progress);
  }, [progress]);

  // Follow the tail — but only while the reader is already at the tail.
  //
  // Scrolling up during a run is how you read a sample that has gone past, and a
  // console that yanks you back down on the next event makes that impossible:
  // the events keep coming, so there is no gap to read in. Once you scroll away
  // the log holds still; return to the bottom and it resumes following.
  //
  // The threshold is not zero because the log grows by a whole line at a time and
  // browsers round fractional scroll positions, so an exact comparison reads as
  // "scrolled up" on a log that is visually at the end.
  const [following, setFollowing] = useState(true);

  useEffect(() => {
    const log = logRef.current;
    if (!log || !following) return;
    log.scrollTo({ top: log.scrollHeight });
  }, [events, following]);

  const currentPhaseIndex = PHASES.findIndex((phase) => phase.key === progress.phase);

  return (
    <div className="space-y-4">
      <ol className="flex flex-wrap items-center gap-x-1.5 gap-y-2 text-xs">
        {PHASES.map((phase, index) => {
          const state =
            progress.terminal === "completed" || index < currentPhaseIndex
              ? "done"
              : index === currentPhaseIndex
                ? "active"
                : "pending";
          return (
            <li key={phase.key} className="flex items-center gap-1.5">
              <span
                title={`${phase.label} — ${phase.help}`}
                className={`inline-flex cursor-help items-center gap-1.5 rounded-md px-2 py-1 ${
                  state === "active"
                    ? "bg-[var(--color-accent-soft)]/40 text-[var(--color-accent)]"
                    : state === "done"
                      ? "text-[var(--color-improve)]"
                      : "text-ink-3"
                }`}
              >
                {state === "active" && !progress.terminal ? (
                  <Loader2 size="0.75rem" className="animate-spin" />
                ) : state === "done" ? (
                  <CheckCircle2 size="0.75rem" />
                ) : (
                  <span className="size-1.5 rounded-full bg-current opacity-40" />
                )}
                {phase.label}
              </span>
              {index < PHASES.length - 1 && <span className="text-ink-3">›</span>}
            </li>
          );
        })}
      </ol>

      {progress.total > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-baseline justify-between text-xs">
            <span
              className="tnum text-ink-1"
              title="Samples answered and scored so far, out of the dataset's total. The discarded warm-up is not counted."
            >
              {progress.done} / {progress.total} samples
            </span>
            <span className="tnum space-x-3 text-ink-2">
              <span
                className="text-[var(--color-improve)]"
                title="Samples whose score cleared the scorer's pass threshold. For counting that means the number was exactly right; other task types have their own thresholds."
              >
                {progress.passed} pass
              </span>
              <span
                className="text-[var(--color-regress)]"
                title="Samples that were answered but scored below the pass threshold. Includes samples cut off at the token limit, which score zero without being wrong answers."
              >
                {progress.failed} fail
              </span>
              {progress.errored > 0 && (
                <span
                  className="text-[var(--color-neutral)]"
                  title="Samples where the request itself failed — a timeout or a lost connection to LM Studio — rather than the model answering badly. Excluded from the timing averages."
                >
                  {progress.errored} error
                </span>
              )}
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-surface-2">
            <div
              className="h-full rounded-full bg-[var(--color-accent)] transition-[width] duration-300"
              style={{ width: `${(progress.done / progress.total) * 100}%` }}
            />
          </div>
        </div>
      )}

      <div className="relative">
        {!following && (
          <button
            onClick={() => setFollowing(true)}
            title="Resume following the newest lines. The log stopped scrolling because you scrolled up; new samples are still arriving and being recorded."
            className="absolute right-3 bottom-3 z-10 flex items-center gap-1.5 rounded-full border border-surface-2 bg-surface-1 px-3 py-1.5 text-[0.6875rem] text-ink-1 shadow-lg hover:text-ink-0"
          >
            <ArrowDown size="0.75rem" />
            Jump to latest
          </button>
        )}
        <div
          ref={logRef}
          // Detaching is driven by the reader's own scrolling, not by a guess at
          // intent: any position more than a couple of lines from the end means
          // they are reading something, and the log holds still until they come
          // back. Without this a run that emits a line every second makes the
          // history unreadable while it is the most interesting.
          onScroll={(event) => {
            const log = event.currentTarget;
            const distanceFromBottom = log.scrollHeight - log.scrollTop - log.clientHeight;
            setFollowing(distanceFromBottom <= STICK_TO_BOTTOM_PX);
          }}
          className="max-h-80 overflow-y-auto rounded-lg border border-surface-2 bg-surface-0 p-3 font-mono text-[0.6875rem] leading-relaxed"
        >
          {events.length === 0 && <p className="text-ink-3">Waiting for the runner…</p>}
          {events.length === 1 && Boolean(events[0].restored) && (
            <p className="text-ink-3">
              Console output is kept in memory for the life of the server process, so a run that
              finished before the last restart has none. The scorecard below is stored and complete.
            </p>
          )}
          {events.map((event) => (
            <LogLine key={event.seq} event={event} />
          ))}
        </div>
      </div>
    </div>
  );
}

function LogLine({ event }: { event: RunEvent }) {
  const time = new Date(String(event.at)).toLocaleTimeString(undefined, { hour12: false });

  if (event.type === "sample") {
    const passed = event.outcome === "pass";
    const errored = Boolean(event.error);
    const truncated = Boolean(event.truncated);
    const answer = String(event.raw_output ?? "").replace(/\s+/g, " ");
    return (
      <div className="flex gap-2 py-px">
        <span className="shrink-0 text-ink-3">{time}</span>
        <span
          className={`shrink-0 ${
            errored
              ? "text-[var(--color-neutral)]"
              : passed
                ? "text-[var(--color-improve)]"
                : "text-[var(--color-regress)]"
          }`}
        >
          {errored ? (
            <CircleSlash size="0.6875rem" className="inline" />
          ) : passed ? (
            <CheckCircle2 size="0.6875rem" className="inline" />
          ) : (
            <XCircle size="0.6875rem" className="inline" />
          )}
        </span>
        <span className="shrink-0 text-ink-2">{String(event.sample_id)}</span>
        <span className="tnum shrink-0 text-ink-3">
          {Number(event.latency_ms ?? 0).toFixed(0)}ms
        </span>
        {truncated && (
          <span
            className="shrink-0 rounded bg-[var(--color-neutral-soft)]/30 px-1 text-[var(--color-neutral)]"
            title="Hit the max_tokens limit while still reasoning, so it never produced an answer."
          >
            cut off
          </span>
        )}
        <span className="truncate text-ink-1" title={errored ? String(event.error) : answer}>
          {errored ? (
            String(event.error)
          ) : answer ? (
            answer
          ) : truncated ? (
            // An empty cell here reads as a rendering fault. Say what happened:
            // the model was still thinking when the budget ran out.
            <span className="text-[var(--color-neutral)]">
              no answer — still reasoning at {Number(event.reasoning_tokens ?? 0)} tokens
            </span>
          ) : (
            <span className="text-ink-3">no answer</span>
          )}
        </span>
      </div>
    );
  }

  const message = String(event.message ?? event.status ?? event.type);
  const tone =
    event.type === "failed"
      ? "text-[var(--color-regress)]"
      : event.type === "completed"
        ? "text-[var(--color-improve)]"
        : event.type === "cancelled" || event.type === "warmup_failed"
          ? "text-[var(--color-neutral)]"
          : "text-ink-2";

  return (
    <div className="flex gap-2 py-px">
      <span className="shrink-0 text-ink-3">{time}</span>
      <span className={tone}>{message}</span>
      {Boolean(event.remedy) && <span className="text-ink-3">→ {String(event.remedy)}</span>}
    </div>
  );
}

/** Fold the event stream into the numbers the header and progress bar need. */
function summarise(events: RunEvent[]): RunProgress {
  const progress: RunProgress = {
    phase: "",
    done: 0,
    total: 0,
    passed: 0,
    failed: 0,
    errored: 0,
    terminal: null,
  };

  for (const event of events) {
    switch (event.type) {
      case "status":
        progress.phase = String(event.status ?? "");
        break;
      case "preflight_ok":
        progress.total = Number(event.sample_count ?? 0);
        break;
      case "sample":
        progress.done = Number(event.index ?? 0) + 1;
        progress.total = Number(event.total ?? progress.total);
        if (event.error) progress.errored += 1;
        else if (event.outcome === "pass") progress.passed += 1;
        else progress.failed += 1;
        break;
      case "completed":
      case "failed":
      case "cancelled":
        progress.terminal = event.type as RunStatus;
        break;
    }
  }

  return progress;
}
