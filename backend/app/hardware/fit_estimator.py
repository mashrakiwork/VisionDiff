"""Can this machine run this Model?

Two independent estimates are combined:

1. **LM Studio's own estimate** (``lms load --estimate-only``). It is architecture
   aware — it knows the real layer count, head configuration and KV layout — so it
   is always preferred when available.
2. **An analytical fallback** used when the CLI is missing or unparseable. It is
   deliberately coarse and is reported as low confidence, because without the
   architecture the KV cache size can only be approximated from parameter count.

Being explicit about which estimate was used matters: a download guard that
silently guesses is worse than one that says "I am not sure".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.core.glossary import FitVerdict
from app.core.logging import get_logger
from app.hardware.probe import HardwareSnapshot, probe_hardware
from app.lmstudio.cli import estimate_model_memory

log = get_logger(__name__)

#: llama.cpp runtime, CUDA context and allocator slack, independent of Model size.
RUNTIME_OVERHEAD_BYTES = 800 * 1024**2

#: Vision encoder plus image-token working set. Vision Models carry a projector
#: and an image tower that a text-only estimate would miss entirely.
VISION_OVERHEAD_BYTES = 600 * 1024**2

#: Coarse KV-cache cost per context token, by parameter tier, assuming grouped
#: query attention and an fp16 cache. Only used by the analytical fallback.
#: These are order-of-magnitude figures, not measurements.
_KV_BYTES_PER_TOKEN: tuple[tuple[float, int], ...] = (
    (2.0, 16 * 1024),
    (4.0, 24 * 1024),
    (9.0, 48 * 1024),
    (15.0, 64 * 1024),
    (35.0, 96 * 1024),
    (float("inf"), 160 * 1024),
)


@dataclass(frozen=True, slots=True)
class FitEstimate:
    """The Fit Estimator's answer for one Model at one configuration."""

    verdict: FitVerdict
    headline: str
    """One-line summary rendered on the Model card."""

    detail: str
    """Full explanation shown in the tooltip and the pre-run confirmation."""

    required_vram_bytes: int
    required_total_bytes: int
    free_vram_bytes: int
    total_ram_bytes: int

    source: str
    """``lmstudio`` or ``analytical``."""

    confidence: str
    """``HIGH`` | ``MEDIUM`` | ``LOW`` | ``UNKNOWN``."""

    fits_in_vram: bool = False
    estimated_slowdown: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "headline": self.headline,
            "detail": self.detail,
            "required_vram_gb": round(self.required_vram_bytes / 1024**3, 2),
            "required_total_gb": round(self.required_total_bytes / 1024**3, 2),
            "free_vram_gb": round(self.free_vram_bytes / 1024**3, 2),
            "source": self.source,
            "confidence": self.confidence,
            "fits_in_vram": self.fits_in_vram,
            "estimated_slowdown": self.estimated_slowdown,
        }


def parse_params_billions(params_string: str) -> float:
    """Parse LM Studio's ``params_string`` into *total* billions of parameters.

    Three forms appear in the wild:

    * ``"8B"`` — a dense model.
    * ``"256x8.4B"`` — mixture of experts, expressed as experts x expert size.
      The product is the total parameter count.
    * ``"26B-A4B"`` — mixture of experts, expressed as total with active params
      after the ``-A``. The leading figure is the total.

    Total is the right number here because it is the weights that must be resident
    in memory; only the active subset participates in any one forward pass, but
    all of it still has to be loaded.
    """
    text = params_string.strip().upper().replace(" ", "")
    if not text:
        return 0.0

    # "26B-A4B" -> "26B". Everything after the active-parameter marker is dropped.
    if "-A" in text:
        text = text.split("-A", 1)[0]

    text = text.removesuffix("B")
    if not text:
        return 0.0

    try:
        if "X" in text:
            experts, size = text.split("X", 1)
            return float(experts) * float(size.removesuffix("B"))
        return float(text)
    except ValueError:
        log.debug("params_string_unparsed", params_string=params_string)
        return 0.0


def _kv_bytes_per_token(params_billions: float) -> int:
    for tier, cost in _KV_BYTES_PER_TOKEN:
        if params_billions <= tier:
            return cost
    return _KV_BYTES_PER_TOKEN[-1][1]


def estimate_analytically(
    *,
    size_bytes: int,
    params_billions: float,
    context_length: int,
    is_vision: bool,
) -> int:
    """Coarse VRAM requirement, in bytes. Used only when the CLI cannot answer."""
    kv_bytes = context_length * _kv_bytes_per_token(params_billions)
    vision_bytes = VISION_OVERHEAD_BYTES if is_vision else 0
    return size_bytes + kv_bytes + vision_bytes + RUNTIME_OVERHEAD_BYTES


async def estimate_fit(
    *,
    model_key: str,
    size_bytes: int,
    params_string: str = "",
    context_length: int = 8192,
    is_vision: bool = True,
    is_loaded: bool = False,
    hardware: HardwareSnapshot | None = None,
    settings: Settings | None = None,
    use_lmstudio_estimate: bool = True,
) -> FitEstimate:
    """Decide whether ``model_key`` can run here, and how well."""
    settings = settings or get_settings()
    hardware = hardware or probe_hardware(settings)
    gpu = hardware.primary_gpu

    required_vram, required_total, source, confidence = await _gather_estimate(
        model_key=model_key,
        size_bytes=size_bytes,
        params_string=params_string,
        context_length=context_length,
        is_vision=is_vision,
        settings=settings,
        use_lmstudio_estimate=use_lmstudio_estimate,
    )

    if gpu is None:
        return FitEstimate(
            verdict=FitVerdict.UNKNOWN,
            headline="GPU state unknown",
            detail=(
                f"No NVIDIA GPU was detected ({hardware.nvml_error or 'no device'}). "
                f"This Model needs roughly "
                f"{required_total / 1024**3:.1f} GB and would run on CPU only."
            ),
            required_vram_bytes=required_vram,
            required_total_bytes=required_total,
            free_vram_bytes=0,
            total_ram_bytes=hardware.total_ram_bytes,
            source=source,
            confidence="UNKNOWN",
        )

    # A Model that is already loaded has settled the question empirically: it is
    # running, on this card, right now. No estimate can overrule that, and the
    # arithmetic below would in fact contradict it — the Model is occupying the
    # very VRAM being measured as "free".
    if is_loaded:
        return FitEstimate(
            verdict=FitVerdict.GREEN,
            headline="Loaded and running",
            detail=(
                f"Currently resident on {gpu.name}. Estimated footprint is about "
                f"{required_vram / 1024**3:.1f} GB at {context_length:,} context."
            ),
            required_vram_bytes=required_vram,
            required_total_bytes=required_total,
            free_vram_bytes=gpu.free_vram_bytes,
            total_ram_bytes=hardware.total_ram_bytes,
            source=source,
            confidence=confidence,
            fits_in_vram=True,
        )

    # Free VRAM, not total: another Model resident in LM Studio is occupying the
    # card right now, and the user needs to know what will actually fit today.
    free_vram = gpu.free_vram_bytes
    headroom = int(required_vram * settings.vram_headroom_ratio)
    fits_in_vram = required_vram + headroom <= free_vram

    if not fits_in_vram and required_vram <= free_vram:
        # It fits, but with no safety margin. Reporting this as CPU offload would
        # produce a negative offload percentage; it is a headroom warning, not a
        # spill.
        return FitEstimate(
            verdict=FitVerdict.AMBER,
            headline="Fits, but with no headroom",
            detail=(
                f"Needs about {required_vram / 1024**3:.1f} GB of "
                f"{free_vram / 1024**3:.1f} GB free VRAM, leaving less than "
                f"{settings.vram_headroom_ratio:.0%} spare. It may fail to load if "
                f"anything else claims VRAM."
            ),
            required_vram_bytes=required_vram,
            required_total_bytes=required_total,
            free_vram_bytes=free_vram,
            total_ram_bytes=hardware.total_ram_bytes,
            source=source,
            confidence=confidence,
            fits_in_vram=True,
            estimated_slowdown="",
        )

    if fits_in_vram:
        return FitEstimate(
            verdict=FitVerdict.GREEN,
            headline=f"Fits on {gpu.name}",
            detail=(
                f"Needs about {required_vram / 1024**3:.1f} GB of "
                f"{free_vram / 1024**3:.1f} GB free VRAM "
                f"at {context_length:,} context. Full GPU offload."
            ),
            required_vram_bytes=required_vram,
            required_total_bytes=required_total,
            free_vram_bytes=free_vram,
            total_ram_bytes=hardware.total_ram_bytes,
            source=source,
            confidence=confidence,
            fits_in_vram=True,
        )

    # Does not fit on the GPU. It can still run if the overflow fits in system RAM,
    # but partial CPU offload is dramatically slower and the user must be told so
    # before committing to a Run that could take hours.
    overflow = required_vram - free_vram
    if overflow <= hardware.available_ram_bytes:
        offload_fraction = overflow / max(required_vram, 1)
        return FitEstimate(
            verdict=FitVerdict.AMBER,
            headline=f"Runs with {offload_fraction:.0%} CPU offload",
            detail=(
                f"Needs about {required_vram / 1024**3:.1f} GB but only "
                f"{free_vram / 1024**3:.1f} GB of VRAM is free, so roughly "
                f"{overflow / 1024**3:.1f} GB spills to system RAM. "
                f"Expect a large slowdown."
            ),
            required_vram_bytes=required_vram,
            required_total_bytes=required_total,
            free_vram_bytes=free_vram,
            total_ram_bytes=hardware.total_ram_bytes,
            source=source,
            confidence=confidence,
            fits_in_vram=False,
            estimated_slowdown=_slowdown_hint(offload_fraction),
        )

    return FitEstimate(
        verdict=FitVerdict.RED,
        headline="Will not fit on this machine",
        detail=(
            f"Needs about {required_total / 1024**3:.1f} GB, which exceeds "
            f"{free_vram / 1024**3:.1f} GB free VRAM plus "
            f"{hardware.available_ram_bytes / 1024**3:.1f} GB available RAM. "
            f"Try a smaller quantisation or a shorter context."
        ),
        required_vram_bytes=required_vram,
        required_total_bytes=required_total,
        free_vram_bytes=free_vram,
        total_ram_bytes=hardware.total_ram_bytes,
        source=source,
        confidence=confidence,
        fits_in_vram=False,
    )


async def _gather_estimate(
    *,
    model_key: str,
    size_bytes: int,
    params_string: str,
    context_length: int,
    is_vision: bool,
    settings: Settings,
    use_lmstudio_estimate: bool,
) -> tuple[int, int, str, str]:
    """Prefer LM Studio's architecture-aware estimate; fall back to the heuristic."""
    if use_lmstudio_estimate:
        cli_estimate = await estimate_model_memory(
            model_key, context_length=context_length, settings=settings
        )
        if cli_estimate is not None and cli_estimate.gpu_bytes > 0:
            return (
                cli_estimate.gpu_bytes,
                max(cli_estimate.total_bytes, cli_estimate.gpu_bytes),
                "lmstudio",
                cli_estimate.confidence,
            )

    required = estimate_analytically(
        size_bytes=size_bytes,
        params_billions=parse_params_billions(params_string),
        context_length=context_length,
        is_vision=is_vision,
    )
    # The heuristic cannot know the architecture, so it never claims high
    # confidence even when it happens to be close.
    return required, required, "analytical", "LOW"


def _slowdown_hint(offload_fraction: float) -> str:
    if offload_fraction < 0.15:
        return "roughly 2-4x slower"
    if offload_fraction < 0.4:
        return "roughly 5-10x slower"
    return "10x slower or worse"


def estimate_download_fit(
    size_bytes: int, hardware: HardwareSnapshot | None = None
) -> tuple[bool, str]:
    """Check free disk before starting a download.

    Separate from VRAM fit: a Model can be perfectly runnable and still not fit on
    the disk, and discovering that halfway through a 15 GB download is miserable.
    """
    hardware = hardware or probe_hardware()
    # Downloads are staged before being finalised, so headroom beyond the file
    # size is required rather than optional.
    needed = int(size_bytes * 1.1)
    if hardware.free_disk_bytes >= needed:
        return True, (
            f"{size_bytes / 1024**3:.1f} GB download, "
            f"{hardware.free_disk_bytes / 1024**3:.0f} GB free on {hardware.disk_path}"
        )
    return False, (
        f"Not enough disk space: needs about {needed / 1024**3:.1f} GB but only "
        f"{hardware.free_disk_bytes / 1024**3:.1f} GB is free on {hardware.disk_path}."
    )
