"""Executing one Run: one Model over one Dataset, start to finish.

The state machine, and why each step is there:

``PREFLIGHT``
    Verify the Dataset on disk still hashes to what the database recorded, check
    ffmpeg exists, confirm the Model is present and vision-capable, and read the
    Fit Estimate. All of this is cheap and all of it is worth doing before
    spending GPU time — a Run that dies on Sample 90 because ffmpeg is missing
    wasted forty minutes that a one-second check would have saved.

``LOADING``
    Unload everything first. A Model left resident by the LM Studio GUI would
    contend for VRAM and make every latency figure a statement about memory
    pressure rather than about the Model.

``WARMING_UP``
    One discarded inference. A freshly loaded Model's first token pays for CUDA
    graph capture, weight paging and vision-tower initialisation, and folding
    that into the average would make whichever Model happened to be measured
    first look slow. The warm-up deliberately uses a *different* prompt from any
    Sample, so it cannot prime LM Studio's prompt cache and make Sample 0
    artificially fast.

``INFERRING``
    Every Sample in Dataset order, scored as it lands. The plan separates
    inference from scoring; doing them together costs nothing — scoring is pure
    and takes microseconds — and it lets the console show a running pass rate
    instead of a progress bar followed by a sudden verdict.

``UNLOADING`` → ``SCORING`` → ``COMPLETED``
    VRAM is released before aggregation, so the machine is free the moment the
    last answer arrives rather than after the arithmetic.

**One bad Sample does not fail a Run.** An inference error is recorded on that
Prediction, scored zero, and the Run continues. The opposite policy throws away
every answer already paid for because the hundredth request timed out.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.errors import (
    DatasetInvalidError,
    InferenceTimeoutError,
    ModelNotFoundError,
    ModelNotVisionCapableError,
    VisionDiffError,
)
from app.core.glossary import RunStatus, ScoreOutcome, TaskType
from app.core.logging import get_logger
from app.datasets.media import normalize_image
from app.datasets.registry import DatasetPackage, find_package
from app.db.base import utcnow
from app.db.models import Dataset, Prediction, Run, Sample
from app.hardware.probe import probe_hardware, used_vram_bytes
from app.lmstudio.client import LMStudioClient
from app.lmstudio.inference import InferenceResult, Sampler, complete_vision, image_data_uri
from app.runs import events, orchestrator
from app.scoring import score_prediction
from app.scoring.registry import registry_manifest

log = get_logger(__name__)

#: The warm-up prompt. Deliberately unlike any Sample prompt so the discarded
#: inference cannot leave a prompt-cache entry that makes Sample 0 look fast.
WARMUP_PROMPT = "Reply with the single word: ready."

#: How much of a reasoning trace to keep per Prediction. Enough to see what the
#: Model was doing when it ran out of budget; not so much that a 120-Sample Run
#: stores a novel.
_REASONING_PREVIEW_CHARS = 600

#: Ceiling on one Sample's inference, in seconds.
#:
#: Generous on purpose. A 26B reasoning Model working through a 4096-token budget
#: on a busy card genuinely takes minutes, and a timeout that fired on a slow but
#: working Model would turn a real measurement into a fabricated failure. What
#: this catches is the other thing: a request that never returns at all, which
#: without a ceiling hangs the Run — and the process-wide lock with it — until
#: somebody notices.
SAMPLE_TIMEOUT_SECONDS = 600.0

#: Attempts per Sample, the first one included.
#:
#: Two, not five. A retry is only worth taking when the failure is plausibly
#: transient — LM Studio still loading the vision tower, a socket dropped between
#: requests — and a Model that refuses a Sample refuses it again, so further
#: attempts buy nothing and cost a multiple of the Run's time. A Sample that
#: fails both attempts is recorded as an error and scored zero; the Run carries
#: on.
SAMPLE_ATTEMPTS = 2

#: Pause between attempts. One second, because the failures worth retrying settle
#: in well under that and the ones that do not are not waiting-out-able.
_RETRY_BACKOFF_SECONDS = 1.0

#: How long to wait for VRAM to actually come back after an unload, and how often
#: to look. LM Studio's unload returns before the driver has finished releasing,
#: so a Comparison that loaded its Candidate the instant the call returned would
#: be measuring a card that still held the Baseline.
_UNLOAD_SETTLE_SECONDS = 15.0
_UNLOAD_POLL_SECONDS = 0.5

#: How much VRAM may still be held after an unload before it counts as *not
#: released*. A card is never at zero — the desktop compositor alone holds a few
#: hundred megabytes — so the check is against what was resident before the load,
#: with this much slack.
_UNLOAD_SLACK_BYTES = 512 * 1024**2


#: Raised out of the Sample loop when a cancel has been requested.
class RunCancelledError(Exception):
    """Cooperative cancellation. Not an error; the Run ends as CANCELLED."""


@dataclass(frozen=True, slots=True)
class _Prepared:
    """What preflight established, passed to the inference loop."""

    package: DatasetPackage
    samples: list[Sample]
    environment: dict[str, Any]


def _sampler_for(run: Run) -> Sampler:
    """The Run's decode conditions, as one object sent on every request.

    Built once per Run rather than assembled at each call site, so the warm-up and
    every Sample provably decode under the same conditions — the warm-up differs
    only in its prompt and its token budget, both of which are deliberate.
    """
    return Sampler(
        temperature=run.temperature,
        seed=run.seed,
        max_tokens=run.max_tokens,
        top_k=run.top_k,
        top_p=run.top_p,
        min_p=run.min_p,
        repeat_penalty=run.repeat_penalty,
        reasoning_effort=str(run.reasoning_effort),
    )


async def execute_run(run_id: str, settings: Settings | None = None) -> None:
    """Take the GPU and run one Run to a terminal status. Never raises.

    The entry point for a standalone Run — the Runs page. A Comparison does not
    come through here: it holds the runner across *both* of its Runs and calls
    :func:`execute_run_locked` twice, so the card is never released between the
    Baseline and the Candidate.
    """
    settings = settings or get_settings()
    from app.db.session import get_session_factory

    async with get_session_factory()() as session:
        run = await session.get(Run, run_id)
        if run is None:
            log.error("execute_run_missing", run_id=run_id)
            return

        async with orchestrator.acquire_runner(
            run_id, run_id=run_id, detail=f"Running {run.model_key}"
        ):
            await execute_run_locked(session, run, settings, owner_id=run_id)


async def execute_run_locked(
    session: AsyncSession, run: Run, settings: Settings, *, owner_id: str
) -> RunStatus:
    """Run the state machine, assuming the caller already holds the runner.

    Never raises: failures are written to the Run row and published as a
    ``failed`` event, because every caller is a fire-and-forget background task
    and an exception escaping here would vanish into the event loop's exception
    handler. The terminal status is returned instead, which is what lets a
    Comparison stop before its Candidate rather than diffing against a Baseline
    that failed.

    ``owner_id`` is who a cancellation would be addressed to: the Run's own id
    for a standalone Run, the Comparison's id when it owns the lock. Cancelling
    either is honoured — a Run inside a Comparison can be stopped from its own
    console, and stopping the Comparison stops whichever Run is executing.
    """
    try:
        await _execute(session, run, settings, owner_id)
        return RunStatus(run.status)
    except RunCancelledError:
        await _finish(session, run, RunStatus.CANCELLED, "Cancelled from the Run Console.")
        events.publish(run.id, "cancelled", message="Cancelled.")
        return RunStatus.CANCELLED
    except VisionDiffError as exc:
        await _finish(session, run, RunStatus.FAILED, exc.message)
        events.publish(run.id, "failed", message=exc.message, remedy=exc.remedy)
        log.error("run_failed", run_id=run.id, error=exc.message)
        return RunStatus.FAILED
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        await _finish(session, run, RunStatus.FAILED, message)
        events.publish(run.id, "failed", message=message)
        log.exception("run_crashed", run_id=run.id)
        return RunStatus.FAILED


async def _execute(session: AsyncSession, run: Run, settings: Settings, owner_id: str) -> None:
    prepared = await _preflight(session, run, settings)

    async with LMStudioClient(settings) as client:
        await _load(session, client, run)
        await _warm_up(session, client, run, prepared, settings)
        await _infer_all(session, client, run, prepared, settings, owner_id)
        await _unload(session, client, run)

    await _score_and_finish(session, run, prepared)


# --- preflight ----------------------------------------------------------------


async def _preflight(session: AsyncSession, run: Run, settings: Settings) -> _Prepared:
    await _set_status(session, run, RunStatus.PREFLIGHT)
    events.publish(run.id, "preflight", message="Checking dataset, model and hardware…")

    dataset = await session.get(Dataset, run.dataset_id)
    if dataset is None:  # pragma: no cover - the API resolves this first.
        raise DatasetInvalidError("The dataset this run points at no longer exists.")

    # Re-read from disk rather than trusting the index. The whole promise of a
    # content hash is that it is checked at the moment it matters, and this is
    # the moment: everything after here is measured against this Ground Truth.
    package = find_package(dataset.slug, settings)
    if package.manifest.content_hash and package.manifest.content_hash != dataset.content_hash:
        raise DatasetInvalidError(
            f"Dataset '{dataset.slug}' changed on disk since it was indexed.",
            remedy="Open the Datasets page to re-sync, then start the run again.",
        )

    if settings.resolve_ffmpeg() is None:
        from app.core.errors import ToolMissingError

        raise ToolMissingError(
            "ffmpeg is required to normalise Sample images before inference.",
            remedy="Install it with 'winget install Gyan.FFmpeg', or set VD_FFMPEG_PATH.",
        )

    async with LMStudioClient(settings) as client:
        record = await client.get_model(run.model_key)
    if record is None:
        raise ModelNotFoundError(
            f"Model '{run.model_key}' is not downloaded.",
            remedy="Download it from the Models page, then start the run again.",
        )
    if not record.is_vision:
        # Guarded at creation too. Re-checked here because the catalog can change
        # between pressing Run and the Run starting.
        raise ModelNotVisionCapableError(
            f"Model '{run.model_key}' cannot accept images.",
            remedy="Pick a vision-capable model.",
        )

    samples = list(
        (
            await session.execute(
                select(Sample).where(Sample.dataset_id == dataset.id).order_by(Sample.ordinal)
            )
        )
        .scalars()
        .all()
    )
    if not samples:
        raise DatasetInvalidError(f"Dataset '{dataset.slug}' has no samples to run.")

    hardware = probe_hardware(settings)
    environment = {
        **hardware.to_provenance(),
        "lmstudio_url": settings.lmstudio_url,
        "model_source": record.source.value,
        # What the Model does about thinking when we say nothing. A Run left on
        # `default` would otherwise record no reasoning condition at all, which is
        # the one case where the Fingerprint cannot speak for itself.
        "model_reasoning_default": record.reasoning_default,
        "model_reasoning_options": record.reasoning_options,
        "scorers": {
            task: f"{name}@v{version}" for task, (name, version) in registry_manifest().items()
        },
    }

    # Snapshot Model identity now: a Model can be deleted and re-downloaded at a
    # different quantisation, and this Report must still say what it measured.
    run.model_display_name = record.display_name
    run.model_publisher = record.publisher
    run.model_architecture = record.architecture
    run.model_quantization = record.quantization
    run.model_params = record.params
    run.model_size_bytes = record.size_bytes
    run.model_variant = run.model_variant or record.variant
    run.environment = environment
    await session.commit()

    events.publish(
        run.id,
        "preflight_ok",
        sample_count=len(samples),
        dataset=f"{dataset.slug}@{dataset.version}",
        model=record.display_name or run.model_key,
        gpu=environment.get("gpu"),
    )
    return _Prepared(package=package, samples=samples, environment=environment)


# --- model lifecycle ----------------------------------------------------------


async def _load(session: AsyncSession, client: LMStudioClient, run: Run) -> None:
    await _set_status(session, run, RunStatus.LOADING)
    events.publish(run.id, "loading", message=f"Loading {run.model_key}…")

    # Everything else out first, so the Model under test has the card to itself.
    await client.unload_all()

    # Read *after* clearing the card and before loading: this is the floor the
    # unload check later measures against, and it is whatever the desktop and
    # other processes hold rather than an assumed zero.
    run.baseline_vram_bytes = used_vram_bytes() or 0

    await client.load_model(run.model_key, context_length=run.context_length)
    orchestrator.mark_resident(run.model_key)

    await _verify_variant(client, run)

    events.publish(run.id, "loaded", message=f"{run.model_key} is resident.")


async def _verify_variant(client: LMStudioClient, run: Run) -> None:
    """Check that the quantisation now resident is the one that was fingerprinted.

    LM Studio's API cannot be asked to load a *particular* quantisation. Verified
    against the shipping build: ``POST /api/v1/models/load`` answers a
    ``key@variant`` with ``model_not_found``, rejects a separate ``variant``
    field outright, and ``lms load key@quant`` says the model does not exist.
    One variant per key is loadable at a time — whichever LM Studio has selected
    — and only its GUI can change which.

    So a Run states its quantisation rather than choosing it, and that leaves a
    gap worth closing. ``model_variant`` is fingerprinted at preflight from
    whatever was selected then; if the selection changes before or between
    loads — a Comparison holds the card across two Runs, and a person can click
    in LM Studio while it works — the Model measured is not the Model the
    Fingerprint names. The result would be filed under an identity it does not
    have, and nothing on screen would say so.

    That is precisely the failure the Fingerprint exists to prevent, and it is
    the same shape as the sampler defaults that were once left unsent: a value
    assumed constant, actually per-installation, never reported back. So it is
    read back and checked, and a mismatch fails the Run instead of quietly
    mislabelling it.
    """
    expected = run.model_variant
    if not expected:
        # Nothing was recorded to check against, which is the case for a catalog
        # surface that does not report variants at all. Silence beats a check
        # that always passes.
        return

    record = await client.get_model(run.model_key)
    actual = record.variant if record else ""
    if not actual or actual == expected:
        return

    raise VisionDiffError(
        f"LM Studio loaded '{run.model_key}@{actual}', but this run was fingerprinted "
        f"against '{run.model_key}@{expected}'.",
        remedy=(
            "The selected quantisation changed after the run was queued. Set it back in "
            "LM Studio — My Models, then the quantisation dropdown — or start a new run, "
            "which will fingerprint whichever variant is selected now."
        ),
    )


async def _unload(session: AsyncSession, client: LMStudioClient, run: Run) -> None:
    """Release the card, then check that it actually came back.

    LM Studio's unload returns before the driver has finished freeing, so a
    Comparison that loaded its Candidate the moment this returned would be
    measuring a card still holding the Baseline — partial CPU offload, and every
    latency figure becomes a statement about memory pressure. Polling until the
    memory drops is what makes "only one model is ever resident" true rather than
    merely intended.

    A card that never comes back is reported, not raised. The Samples are already
    measured and the Run's own numbers are unaffected; what is at risk is the
    *next* Run, and the honest thing is to say so on this one rather than to
    discard a completed measurement.
    """
    await _set_status(session, run, RunStatus.UNLOADING)
    events.publish(run.id, "unloading", message="Releasing VRAM…")
    await client.unload_model(run.model_key)
    orchestrator.mark_unloaded(run.model_key)

    await _verify_vram_released(run)


async def _verify_vram_released(run: Run) -> None:
    """Poll NVML until VRAM returns to its pre-load level, or give up saying so."""
    # `or 0` rather than trusting the column default: SQLAlchemy applies defaults
    # on flush, so the attribute is None on a Run that has not been inserted yet,
    # and NULL on any row written before this column existed.
    baseline = run.baseline_vram_bytes or 0
    floor = baseline + _UNLOAD_SLACK_BYTES
    deadline = asyncio.get_running_loop().time() + _UNLOAD_SETTLE_SECONDS

    while True:
        used = used_vram_bytes()
        if used is None:
            # No NVML: nothing to verify against, and saying nothing is better
            # than implying a check that did not happen.
            return
        if used <= floor:
            events.publish(
                run.id,
                "vram_released",
                used_mb=round(used / 1024**2),
                message="VRAM released.",
            )
            return
        if asyncio.get_running_loop().time() >= deadline:
            held_mb = round((used - baseline) / 1024**2)
            log.warning("vram_not_released", run_id=run.id, still_held_mb=held_mb)
            events.publish(
                run.id,
                "vram_not_released",
                still_held_mb=held_mb,
                message=(
                    f"{held_mb} MB still held {_UNLOAD_SETTLE_SECONDS:.0f}s after unloading. "
                    "The next model may be forced to offload to CPU."
                ),
            )
            return
        await asyncio.sleep(_UNLOAD_POLL_SECONDS)


async def _warm_up(
    session: AsyncSession,
    client: LMStudioClient,
    run: Run,
    prepared: _Prepared,
    settings: Settings,
) -> None:
    await _set_status(session, run, RunStatus.WARMING_UP)
    events.publish(run.id, "warming_up", message="Discarding one warm-up inference…")

    first = prepared.samples[0]
    try:
        uris = await _image_uris(prepared.package, first, settings)
        result = await complete_vision(
            client,
            model_key=run.model_key,
            prompt=WARMUP_PROMPT,
            image_uris=uris,
            # Short budget: this measures nothing, it only pays the first-token
            # cost. Everything else matches the real Samples, so the warm-up
            # exercises the same code path it is meant to warm.
            sampler=replace(_sampler_for(run), max_tokens=16),
        )
        events.publish(
            run.id,
            "warmed_up",
            message="Warm-up discarded.",
            discarded_ttft_ms=round(result.ttft_ms, 1),
        )
    except VisionDiffError as exc:
        # A failed warm-up is not fatal on its own — the real Samples may still
        # work — but it is the first sign of a broken setup, so it is surfaced.
        events.publish(run.id, "warmup_failed", message=exc.message)


# --- inference ----------------------------------------------------------------


async def _infer_all(
    session: AsyncSession,
    client: LMStudioClient,
    run: Run,
    prepared: _Prepared,
    settings: Settings,
    owner_id: str,
) -> None:
    await _set_status(session, run, RunStatus.INFERRING)
    total = len(prepared.samples)

    for index, sample in enumerate(prepared.samples):
        # Both ids are checked: inside a Comparison the lock is held by the
        # Comparison, but the Run still has its own console with its own cancel
        # button, and a cancel that silently did nothing would be worse than not
        # offering it.
        if orchestrator.is_cancelled(run.id) or orchestrator.is_cancelled(owner_id):
            raise RunCancelledError

        prediction = await _infer_one(client, run, sample, prepared.package, settings)

        # Sampled per Sample rather than once at the end: VRAM peaks while a
        # request is in flight — the KV cache grows with the conversation and the
        # vision tower allocates per image — and a reading taken after the last
        # answer would miss all of it. One NVML call, microseconds.
        if (used := used_vram_bytes()) is not None:
            run.peak_vram_bytes = max(run.peak_vram_bytes or 0, used)

        session.add(prediction)
        # Committed per Sample so the console and a mid-Run refresh see real
        # progress, and so a crash keeps the answers already paid for.
        await session.commit()

        events.publish(
            run.id,
            "sample",
            index=index,
            total=total,
            sample_id=sample.external_id,
            task_type=str(sample.task_type),
            score=round(prediction.score, 4),
            outcome=str(prediction.outcome),
            latency_ms=round(prediction.latency_ms, 1),
            ttft_ms=round(prediction.ttft_ms, 1),
            tokens_out=prediction.tokens_out,
            raw_output=prediction.raw_output[:280],
            error=prediction.error_message,
            # Without these the console shows a blank where the answer should be
            # and gives the reader no way to tell a silent model from one that
            # was cut off mid-thought. They are the same empty string on screen
            # and completely different findings.
            truncated=bool((prediction.score_detail or {}).get("truncated")),
            reasoning_tokens=int((prediction.score_detail or {}).get("reasoning_tokens", 0)),
        )
        # Yield to the event loop so SSE subscribers flush between Samples.
        await asyncio.sleep(0)


async def _infer_one(
    client: LMStudioClient,
    run: Run,
    sample: Sample,
    package: DatasetPackage,
    settings: Settings,
) -> Prediction:
    prediction = Prediction(run_id=run.id, sample_id=sample.id)

    try:
        uris = await _image_uris(package, sample, settings)
        result = await _complete_with_retries(client, run, sample, uris)
    except VisionDiffError as exc:
        # Recorded and scored zero. Losing one Sample is survivable; discarding a
        # Run that is ninety Samples in is not.
        prediction.error_message = exc.message
        prediction.outcome = ScoreOutcome.FAIL
        prediction.scorer_name = "error"
        # Set explicitly rather than left to the column default. The default
        # writes SQL NULL, which a pre-existing database still has a NOT NULL
        # constraint on; assigning None writes JSON null and works either way.
        # Without this, the first inference error fails the whole Run on commit —
        # exactly the outcome the per-Sample error handling exists to prevent.
        prediction.parsed_output = None
        return prediction

    _apply_telemetry(prediction, result)

    scored = score_prediction(
        task_type=TaskType(sample.task_type),
        raw_output=result.text,
        ground_truth=sample.ground_truth,
        choices=sample.choices,
    )
    prediction.raw_output = result.text
    prediction.parsed_output = scored.parsed
    prediction.score = scored.score
    prediction.outcome = scored.outcome
    prediction.scorer_name = scored.scorer_name
    prediction.score_detail = {
        **scored.detail,
        "scorer_version": scored.scorer_version,
        # Generation facts, kept beside the Score because they are what tells a
        # reader whether the Score means anything. A truncated reply scores zero
        # and is *not* a wrong answer — see InferenceResult.truncated.
        "finish_reason": result.finish_reason,
        "truncated": result.truncated,
        "reasoning_tokens": result.reasoning_tokens,
        "reasoning_preview": result.reasoning_text[:_REASONING_PREVIEW_CHARS],
    }
    return prediction


async def _complete_with_retries(
    client: LMStudioClient,
    run: Run,
    sample: Sample,
    uris: list[str],
) -> InferenceResult:
    """One Sample's inference, bounded in both time and attempts.

    **The timeout is a deadlock guard, not a performance limit.** It is set high
    enough that a slow-but-working Model is never cut off, because a timeout that
    fired on a reasoning Model grinding through its budget would turn a real
    measurement into a fabricated failure — the worst possible outcome for a tool
    whose argument is that its numbers are real. What it catches is a request
    that never returns at all, which without it holds the process-wide lock
    indefinitely and takes every later Run with it.

    **Retries are for transient failures only, and there is exactly one.** A
    dropped socket or a vision tower still initialising is worth a second look; a
    Model that refuses a Sample refuses it again, and further attempts would
    multiply the Run's cost for nothing. A timeout is *not* retried at all — the
    Sample has already had ten minutes, and spending ten more is how one bad
    Sample eats an afternoon.

    Whatever finally fails is raised as a ``VisionDiffError`` and the caller
    records it on the Prediction, so the Run continues either way.
    """
    last: VisionDiffError | None = None

    for attempt in range(1, SAMPLE_ATTEMPTS + 1):
        try:
            return await asyncio.wait_for(
                complete_vision(
                    client,
                    model_key=run.model_key,
                    prompt=sample.prompt,
                    image_uris=uris,
                    sampler=_sampler_for(run),
                ),
                timeout=SAMPLE_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            log.warning(
                "sample_timed_out",
                run_id=run.id,
                sample_id=sample.external_id,
                seconds=SAMPLE_TIMEOUT_SECONDS,
            )
            raise InferenceTimeoutError(
                f"No response after {SAMPLE_TIMEOUT_SECONDS:.0f}s.",
                remedy=(
                    "The model may be stuck. Lower max_tokens, or check LM Studio's "
                    "own log for this request."
                ),
            ) from exc
        except VisionDiffError as exc:
            last = exc
            if attempt == SAMPLE_ATTEMPTS:
                break
            log.info(
                "sample_retrying",
                run_id=run.id,
                sample_id=sample.external_id,
                attempt=attempt,
                error=exc.message,
            )
            events.publish(
                run.id,
                "sample_retry",
                sample_id=sample.external_id,
                attempt=attempt,
                message=f"{exc.message} Retrying once.",
            )
            await asyncio.sleep(_RETRY_BACKOFF_SECONDS)

    assert last is not None
    raise last


def _apply_telemetry(prediction: Prediction, result: InferenceResult) -> None:
    prediction.latency_ms = result.latency_ms
    prediction.ttft_ms = result.ttft_ms
    prediction.tokens_in = result.tokens_in
    prediction.tokens_out = result.tokens_out
    prediction.tokens_per_second = result.tokens_per_second


async def _image_uris(package: DatasetPackage, sample: Sample, settings: Settings) -> list[str]:
    """Normalise every image for a Sample and encode it for the request.

    Normalisation is the fairness step: both Models receive the bytes ffmpeg
    produced, cached by source content hash, never the original file.
    """
    uris: list[str] = []
    for relative in sample.image_paths or []:
        source: Path = package.image_path(relative)
        normalized = await normalize_image(source, settings)
        uris.append(image_data_uri(normalized))
    return uris


# --- aggregation --------------------------------------------------------------


async def _score_and_finish(session: AsyncSession, run: Run, prepared: _Prepared) -> None:
    await _set_status(session, run, RunStatus.SCORING)
    events.publish(run.id, "scoring", message="Aggregating the scorecard…")

    predictions = list(
        (await session.execute(select(Prediction).where(Prediction.run_id == run.id)))
        .scalars()
        .all()
    )

    answered = [p for p in predictions if not p.error_message]
    run.pass_count = sum(1 for p in predictions if p.outcome == ScoreOutcome.PASS)
    run.fail_count = len(predictions) - run.pass_count
    run.error_count = len(predictions) - len(answered)
    run.mean_score = _mean(p.score for p in predictions)

    # Timing averages exclude errored Samples: a request that failed after two
    # seconds is not a two-second answer, and averaging it in would flatter a
    # Model that failed fast.
    run.mean_latency_ms = _mean(p.latency_ms for p in answered)
    run.mean_ttft_ms = _mean(p.ttft_ms for p in answered)
    run.mean_tokens_per_second = _mean(p.tokens_per_second for p in answered)
    run.total_wall_clock_ms = sum(p.latency_ms for p in predictions)

    by_task: dict[str, list[float]] = {}
    by_difficulty: dict[str, list[float]] = {}
    sample_by_id = {s.id: s for s in prepared.samples}
    for prediction in predictions:
        sample = sample_by_id.get(prediction.sample_id)
        if sample is None:  # pragma: no cover - foreign key guarantees this.
            continue
        by_task.setdefault(str(sample.task_type), []).append(prediction.score)
        if sample.difficulty:
            by_difficulty.setdefault(sample.difficulty, []).append(prediction.score)

    # Samples the Model never finished answering because it hit max_tokens. These
    # score zero but are not wrong answers, and a Run with many of them is not a
    # measurement of the Model's vision — it is a measurement of the token budget.
    # Counted so the Report can say so instead of quietly averaging them in.
    truncated = sum(1 for p in predictions if (p.score_detail or {}).get("truncated"))

    # How much a Model spent to answer. This is the point of recording rather
    # than capping: a Model that needs four thousand tokens to count triangles is
    # not misconfigured, it is expensive, and expense is a property worth
    # comparing alongside accuracy.
    reasoning_per_sample = [
        int((p.score_detail or {}).get("reasoning_tokens", 0)) for p in predictions
    ]

    run.scorecard = {
        "sample_count": len(predictions),
        "mean_score": round(run.mean_score, 4),
        "pass_rate": round(run.pass_count / len(predictions), 4) if predictions else 0.0,
        "truncated_count": truncated,
        "reasoning_sample_count": sum(1 for count in reasoning_per_sample if count),
        "mean_tokens_out": round(_mean(p.tokens_out for p in predictions), 1),
        "max_tokens_out": max((p.tokens_out for p in predictions), default=0),
        "mean_reasoning_tokens": round(_mean(reasoning_per_sample), 1),
        "max_reasoning_tokens": max(reasoning_per_sample, default=0),
        #: The budget this Run was given. Recorded on the Scorecard as well as the
        #: Run so a Report can state the ceiling next to how often it was hit.
        "token_budget": run.max_tokens,
        "by_task_type": {task: round(_mean(v), 4) for task, v in sorted(by_task.items())},
        "by_difficulty": {band: round(_mean(v), 4) for band, v in sorted(by_difficulty.items())},
        "scorers": prepared.environment.get("scorers", {}),
    }

    await _finish(session, run, RunStatus.COMPLETED, "")
    events.publish(
        run.id,
        "completed",
        message="Run complete.",
        mean_score=round(run.mean_score, 4),
        pass_count=run.pass_count,
        fail_count=run.fail_count,
        error_count=run.error_count,
        mean_latency_ms=round(run.mean_latency_ms, 1),
        mean_ttft_ms=round(run.mean_ttft_ms, 1),
        mean_tokens_per_second=round(run.mean_tokens_per_second, 2),
    )


def _mean(values: Any) -> float:
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0


async def _set_status(session: AsyncSession, run: Run, status: RunStatus) -> None:
    run.status = status
    if status == RunStatus.PREFLIGHT and run.started_at is None:
        run.started_at = utcnow()
    await session.commit()
    events.publish(run.id, "status", status=str(status))


async def _finish(session: AsyncSession, run: Run, status: RunStatus, message: str) -> None:
    run.status = status
    run.error_message = message
    run.completed_at = utcnow()
    await session.commit()
