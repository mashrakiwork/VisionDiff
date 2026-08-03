"""Fit Estimator behaviour.

The parameter-string cases are all real strings observed from LM Studio, not
invented ones — the MoE forms in particular were silently parsing to 0.0 before
these tests existed.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.glossary import FitVerdict
from app.hardware.fit_estimator import (
    RUNTIME_OVERHEAD_BYTES,
    VISION_OVERHEAD_BYTES,
    estimate_analytically,
    estimate_download_fit,
    estimate_fit,
    parse_params_billions,
)
from app.hardware.probe import GpuInfo, HardwareSnapshot

GB = 1024**3


def make_hardware(
    *, free_vram_gb: float, total_vram_gb: float = 16.0, available_ram_gb: float = 80.0
) -> HardwareSnapshot:
    return HardwareSnapshot(
        gpus=[
            GpuInfo(
                index=0,
                name="NVIDIA GeForce RTX 4080",
                total_vram_bytes=int(total_vram_gb * GB),
                free_vram_bytes=int(free_vram_gb * GB),
                used_vram_bytes=int((total_vram_gb - free_vram_gb) * GB),
                driver_version="610.88",
                compute_capability="8.9",
            )
        ],
        cuda_available=True,
        total_ram_bytes=int(96 * GB),
        available_ram_bytes=int(available_ram_gb * GB),
    )


# --- parameter parsing -------------------------------------------------------


@pytest.mark.parametrize(
    ("params_string", "expected"),
    [
        ("8B", 8.0),
        ("1.5B", 1.5),
        ("256x8.4B", 2150.4),  # MoE expressed as experts x expert size
        ("26B-A4B", 26.0),  # MoE expressed as total with active params
        ("235B-A22B", 235.0),
        ("", 0.0),
        ("unknown", 0.0),
    ],
)
def test_parse_params_billions(params_string: str, expected: float) -> None:
    assert parse_params_billions(params_string) == pytest.approx(expected)


def test_moe_total_params_used_not_active() -> None:
    """Total, not active, is what has to be resident in memory."""
    assert parse_params_billions("26B-A4B") == 26.0


# --- analytical estimate -----------------------------------------------------


def test_analytical_estimate_includes_vision_overhead() -> None:
    kwargs = {"size_bytes": 4 * GB, "params_billions": 7.0, "context_length": 8192}

    with_vision = estimate_analytically(**kwargs, is_vision=True)  # type: ignore[arg-type]
    without = estimate_analytically(**kwargs, is_vision=False)  # type: ignore[arg-type]

    assert with_vision - without == VISION_OVERHEAD_BYTES


def test_analytical_estimate_scales_with_context() -> None:
    small = estimate_analytically(
        size_bytes=4 * GB, params_billions=7.0, context_length=2048, is_vision=True
    )
    large = estimate_analytically(
        size_bytes=4 * GB, params_billions=7.0, context_length=32768, is_vision=True
    )

    assert large > small


def test_analytical_estimate_floor_is_weights_plus_overhead() -> None:
    estimate = estimate_analytically(
        size_bytes=4 * GB, params_billions=7.0, context_length=512, is_vision=False
    )

    assert estimate > 4 * GB + RUNTIME_OVERHEAD_BYTES


# --- verdicts ----------------------------------------------------------------


async def test_green_when_model_fits_with_headroom() -> None:
    fit = await estimate_fit(
        model_key="test/small",
        size_bytes=4 * GB,
        params_string="7B",
        context_length=8192,
        hardware=make_hardware(free_vram_gb=15.0),
        settings=Settings(),
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.GREEN
    assert fit.fits_in_vram is True


async def test_amber_when_overflow_fits_in_system_ram() -> None:
    fit = await estimate_fit(
        model_key="test/big",
        size_bytes=20 * GB,
        params_string="30B",
        context_length=8192,
        hardware=make_hardware(free_vram_gb=15.0),
        settings=Settings(),
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.AMBER
    assert fit.estimated_slowdown != ""


async def test_red_when_it_exceeds_vram_and_ram() -> None:
    fit = await estimate_fit(
        model_key="test/huge",
        size_bytes=200 * GB,
        params_string="405B",
        context_length=8192,
        hardware=make_hardware(free_vram_gb=15.0, available_ram_gb=32.0),
        settings=Settings(),
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.RED


async def test_unknown_without_a_gpu() -> None:
    fit = await estimate_fit(
        model_key="test/small",
        size_bytes=4 * GB,
        params_string="7B",
        hardware=HardwareSnapshot(nvml_error="no driver"),
        settings=Settings(),
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.UNKNOWN


async def test_already_loaded_model_is_green_not_amber() -> None:
    """A resident Model occupies the very VRAM being measured.

    Without adding its own footprint back, the estimator would report that a Model
    cannot fit while it is visibly running — which is what it used to do.
    """
    hardware = make_hardware(free_vram_gb=1.4, total_vram_gb=16.0)

    fit = await estimate_fit(
        model_key="google/gemma-4-26b-a4b-qat",
        size_bytes=14 * GB,
        params_string="26B-A4B",
        context_length=8192,
        is_loaded=True,
        hardware=hardware,
        settings=Settings(),
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.GREEN
    assert fit.headline == "Loaded and running"
    # The reported free VRAM stays truthful — only the comparison is adjusted.
    assert fit.free_vram_bytes == int(1.4 * GB)


async def test_headroom_ratio_is_respected() -> None:
    """A Model that only just fits is not GREEN; it needs headroom."""
    hardware = make_hardware(free_vram_gb=6.0)
    settings = Settings(vram_headroom_ratio=0.5)

    fit = await estimate_fit(
        model_key="test/borderline",
        size_bytes=4 * GB,
        params_string="7B",
        context_length=4096,
        hardware=hardware,
        settings=settings,
        use_lmstudio_estimate=False,
    )

    assert fit.verdict is FitVerdict.AMBER
    assert fit.headline == "Fits, but with no headroom"


async def test_offload_percentage_is_never_negative() -> None:
    """Regression guard.

    When a Model fits in raw VRAM but fails the headroom check, subtracting free
    from required yields a negative number. That once surfaced to the user as
    "Runs with -9% CPU offload".
    """
    hardware = make_hardware(free_vram_gb=6.0)
    settings = Settings(vram_headroom_ratio=0.5)

    fit = await estimate_fit(
        model_key="test/borderline",
        size_bytes=4 * GB,
        params_string="7B",
        context_length=4096,
        hardware=hardware,
        settings=settings,
        use_lmstudio_estimate=False,
    )

    assert "-" not in fit.headline


# --- disk --------------------------------------------------------------------


def test_download_blocked_when_disk_is_short() -> None:
    hardware = HardwareSnapshot(free_disk_bytes=int(2 * GB), disk_path="C:\\")

    ok, detail = estimate_download_fit(int(15 * GB), hardware)

    assert ok is False
    assert "Not enough disk space" in detail


def test_download_requires_headroom_beyond_file_size() -> None:
    """Downloads are staged before finalising, so exact-fit is not enough."""
    hardware = HardwareSnapshot(free_disk_bytes=int(10.05 * GB), disk_path="C:\\")

    ok, _ = estimate_download_fit(int(10 * GB), hardware)

    assert ok is False
