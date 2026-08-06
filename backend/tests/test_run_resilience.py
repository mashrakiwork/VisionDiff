"""The three guards around a Sample: a timeout, a retry, and a VRAM check.

None of these changes what a Run measures. All three exist so that a Run which
goes wrong fails in a bounded, visible way instead of taking the process-wide
lock with it — and so that the one number a Report prints about memory is a
number somebody actually read.

Exercised through the executor's own helpers with a fake inference call, because
what is under test is the control flow around the request rather than the
request. The NVML reader is stubbed for the same reason: CI has no GPU, and a
test that skipped without one would assert nothing on the machine that matters.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.core.errors import InferenceTimeoutError, LMStudioApiError, VisionDiffError
from app.db.models import Run, Sample
from app.runs import executor


@pytest.fixture
def run() -> Run:
    return Run(id="run-1", fingerprint="f" * 64, dataset_id="d", model_key="qwen/qwen3-vl-2b")


@pytest.fixture
def sample() -> Sample:
    return Sample(
        id="s-1",
        external_id="ocr-0001",
        ordinal=0,
        task_type="ocr_text",
        prompt="Transcribe the text.",
        image_paths=["images/x.png"],
        ground_truth="VALUE",
    )


# --- retries ------------------------------------------------------------------


async def test_a_transient_failure_is_retried_once(
    run: Run, sample: Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped socket deserves a second look; the Sample is not lost to it."""
    attempts = 0

    async def flaky(*_args: Any, **_kwargs: Any) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise LMStudioApiError("connection reset")
        return "answered"

    monkeypatch.setattr(executor, "complete_vision", flaky)
    monkeypatch.setattr(executor, "_RETRY_BACKOFF_SECONDS", 0)

    result = await executor._complete_with_retries(object(), run, sample, [])

    assert result == "answered"
    assert attempts == 2


async def test_retries_are_bounded(
    run: Run, sample: Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Model that refuses a Sample refuses it again.

    Unbounded retries would multiply a Run's cost by however many Samples fail,
    which on a 120-Sample Dataset is how an afternoon disappears.
    """
    attempts = 0

    async def always_fails(*_args: Any, **_kwargs: Any) -> str:
        nonlocal attempts
        attempts += 1
        raise LMStudioApiError("model refused the image")

    monkeypatch.setattr(executor, "complete_vision", always_fails)
    monkeypatch.setattr(executor, "_RETRY_BACKOFF_SECONDS", 0)

    with pytest.raises(LMStudioApiError):
        await executor._complete_with_retries(object(), run, sample, [])

    assert attempts == executor.SAMPLE_ATTEMPTS


# --- the timeout --------------------------------------------------------------


async def test_a_hung_request_is_cut_off(
    run: Run, sample: Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without this the lock is held for as long as LM Studio stays silent."""

    async def never_returns(*_args: Any, **_kwargs: Any) -> str:
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    monkeypatch.setattr(executor, "complete_vision", never_returns)
    monkeypatch.setattr(executor, "SAMPLE_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(InferenceTimeoutError):
        await executor._complete_with_retries(object(), run, sample, [])


async def test_a_timeout_is_not_retried(
    run: Run, sample: Sample, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Sample already had its whole budget. Spending it twice helps nobody."""
    attempts = 0

    async def never_returns(*_args: Any, **_kwargs: Any) -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    monkeypatch.setattr(executor, "complete_vision", never_returns)
    monkeypatch.setattr(executor, "SAMPLE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(executor, "_RETRY_BACKOFF_SECONDS", 0)

    with pytest.raises(InferenceTimeoutError):
        await executor._complete_with_retries(object(), run, sample, [])

    assert attempts == 1


async def test_the_default_ceiling_is_generous(run: Run) -> None:
    """A guard against deadlock, not a performance limit.

    Pinned because the failure mode of getting this wrong is silent and severe:
    a ceiling short enough to fire on a slow-but-working reasoning Model turns a
    real measurement into a fabricated zero, and the Report would not say so.
    """
    assert executor.SAMPLE_TIMEOUT_SECONDS >= 300


# --- VRAM ---------------------------------------------------------------------


async def test_unload_is_verified_against_the_pre_load_floor(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card is never at zero, so the check is relative, not absolute."""
    run.baseline_vram_bytes = 2 * 1024**3
    published: list[tuple[str, dict[str, Any]]] = []

    monkeypatch.setattr(
        executor.events,
        "publish",
        lambda _id, kind, **fields: published.append((kind, fields)),
    )
    # Still 300 MB above the floor — inside the slack, so this is released.
    monkeypatch.setattr(
        executor, "used_vram_bytes", lambda: run.baseline_vram_bytes + 300 * 1024**2
    )

    await executor._verify_vram_released(run)

    assert [kind for kind, _ in published] == ["vram_released"]


async def test_vram_that_never_comes_back_is_reported_not_raised(
    run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Samples are already measured; what is at risk is the *next* Run.

    Discarding a completed measurement over a leak that will affect somebody
    else's would be the wrong trade, so this warns and returns.
    """
    run.baseline_vram_bytes = 1 * 1024**3
    published: list[tuple[str, dict[str, Any]]] = []

    monkeypatch.setattr(
        executor.events,
        "publish",
        lambda _id, kind, **fields: published.append((kind, fields)),
    )
    monkeypatch.setattr(executor, "used_vram_bytes", lambda: 9 * 1024**3)
    monkeypatch.setattr(executor, "_UNLOAD_SETTLE_SECONDS", 0.05)
    monkeypatch.setattr(executor, "_UNLOAD_POLL_SECONDS", 0.01)

    await executor._verify_vram_released(run)

    kinds = [kind for kind, _ in published]
    assert kinds == ["vram_not_released"]
    assert published[0][1]["still_held_mb"] == 8192


async def test_no_nvml_means_no_claim(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine with no NVIDIA driver has nothing to verify.

    Saying nothing beats publishing a "released" event for a check that never
    ran — the whole point of the event is that somebody looked.
    """
    published: list[str] = []
    monkeypatch.setattr(executor.events, "publish", lambda _id, kind, **_f: published.append(kind))
    monkeypatch.setattr(executor, "used_vram_bytes", lambda: None)

    await executor._verify_vram_released(run)

    assert published == []


# --- the quantisation actually loaded -----------------------------------------


class _Catalog:
    """Just enough LM Studio client to answer `get_model`."""

    def __init__(self, variant: str | None) -> None:
        self.variant = variant

    async def get_model(self, _key: str) -> Any:
        if self.variant is None:
            return None
        return SimpleNamespace(variant=self.variant)


async def test_a_swapped_quantisation_fails_the_run(run: Run) -> None:
    """The gap left by LM Studio being unable to load a chosen variant.

    `model_variant` is fingerprinted at preflight from whatever was selected
    then. Nothing stops somebody changing the selection in LM Studio while a
    comparison holds the card across two runs — and the second run would then be
    measured on a different quantisation than its fingerprint names, filed under
    an identity it does not have.
    """
    run.model_variant = "q4_k_m"

    with pytest.raises(VisionDiffError, match="q8_0"):
        await executor._verify_variant(_Catalog("q8_0"), run)


async def test_the_expected_quantisation_passes(run: Run) -> None:
    run.model_variant = "q4_k_m"
    await executor._verify_variant(_Catalog("q4_k_m"), run)


async def test_a_catalog_that_reports_no_variant_makes_no_claim(run: Run) -> None:
    """The v0 and CLI surfaces do not report quantisations at all.

    A check that cannot fail is worse than no check: it would read as verified.
    """
    run.model_variant = "q4_k_m"
    await executor._verify_variant(_Catalog(""), run)
    await executor._verify_variant(_Catalog(None), run)
