"""Hardware inventory.

Every value here is measured, never assumed. The Fit Estimator, the download
guard and the Comparison Report's provenance block all read from this module, so
a wrong number here silently corrupts three separate features.

NVML is the source of truth for GPU state. It is loaded lazily and every call is
tolerant of its absence: VisionDiff must still start on a machine with no NVIDIA
GPU, it simply reports ``UNKNOWN`` fit verdicts.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import psutil

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GpuInfo:
    index: int
    name: str
    total_vram_bytes: int
    free_vram_bytes: int
    used_vram_bytes: int
    driver_version: str
    compute_capability: str
    temperature_c: int | None = None
    utilization_percent: int | None = None

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / 1024**3

    @property
    def free_vram_gb(self) -> float:
        return self.free_vram_bytes / 1024**3


@dataclass(frozen=True, slots=True)
class HardwareSnapshot:
    """A point-in-time reading of the machine."""

    gpus: list[GpuInfo] = field(default_factory=list)
    cuda_available: bool = False
    nvml_error: str = ""

    cpu_name: str = ""
    cpu_physical_cores: int = 0
    cpu_logical_cores: int = 0

    total_ram_bytes: int = 0
    available_ram_bytes: int = 0

    free_disk_bytes: int = 0
    total_disk_bytes: int = 0
    disk_path: str = ""

    ffmpeg_path: str = ""
    platform: str = ""

    @property
    def primary_gpu(self) -> GpuInfo | None:
        """The GPU VisionDiff plans against.

        LM Studio loads onto one device by default, so the largest-VRAM GPU is the
        one whose capacity actually constrains a Run.
        """
        return max(self.gpus, key=lambda g: g.total_vram_bytes) if self.gpus else None

    def to_provenance(self) -> dict[str, Any]:
        """Compact form embedded in every Run for reproducibility."""
        gpu = self.primary_gpu
        return {
            "gpu": gpu.name if gpu else None,
            "gpu_vram_gb": round(gpu.total_vram_gb, 2) if gpu else None,
            "driver_version": gpu.driver_version if gpu else None,
            "compute_capability": gpu.compute_capability if gpu else None,
            "cuda_available": self.cuda_available,
            "cpu": self.cpu_name,
            "cpu_cores": self.cpu_physical_cores,
            "ram_gb": round(self.total_ram_bytes / 1024**3, 1),
            "platform": self.platform,
        }


# --- NVML --------------------------------------------------------------------


@lru_cache(maxsize=1)
def _nvml() -> Any | None:
    """Import and initialise NVML once, or return None if unavailable."""
    try:
        import pynvml
    except ImportError:
        log.info("nvml_not_installed")
        return None

    try:
        pynvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - any NVML failure means "no GPU data".
        log.info("nvml_init_failed", error=str(exc))
        return None
    return pynvml


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _read_gpus() -> tuple[list[GpuInfo], str]:
    pynvml = _nvml()
    if pynvml is None:
        return [], "NVML unavailable (no NVIDIA driver, or pynvml not installed)"

    try:
        driver = _decode(pynvml.nvmlSystemGetDriverVersion())
        count = pynvml.nvmlDeviceGetCount()
    except Exception as exc:  # noqa: BLE001 - degrade to "no GPUs", never crash.
        return [], f"NVML query failed: {exc}"

    gpus: list[GpuInfo] = []
    for index in range(count):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            gpus.append(
                GpuInfo(
                    index=index,
                    name=_decode(pynvml.nvmlDeviceGetName(handle)),
                    total_vram_bytes=int(memory.total),
                    free_vram_bytes=int(memory.free),
                    used_vram_bytes=int(memory.used),
                    driver_version=driver,
                    compute_capability=f"{major}.{minor}",
                    # `handle` is bound as a default argument rather than closed
                    # over: a late-binding closure would read whichever handle the
                    # loop happened to end on.
                    temperature_c=_try(
                        lambda h=handle: pynvml.nvmlDeviceGetTemperature(
                            h, pynvml.NVML_TEMPERATURE_GPU
                        )
                    ),
                    utilization_percent=_try(
                        lambda h=handle: pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                    ),
                )
            )
        except Exception as exc:  # noqa: BLE001 - one bad GPU must not hide the rest.
            log.warning("nvml_device_read_failed", index=index, error=str(exc))

    return gpus, ""


def _try(fn: Any) -> int | None:
    """Optional NVML reading — temperature and utilisation are nice-to-have."""
    try:
        return int(fn())
    except Exception:  # noqa: BLE001 - optional telemetry.
        return None


def used_vram_bytes() -> int | None:
    """VRAM in use on the primary GPU, right now. ``None`` when NVML cannot say.

    A single NVML call rather than a full :func:`probe_hardware`, because this is
    sampled once per Sample during a Run: the full probe also shells out for a CPU
    name and stats the disk, which is several milliseconds of work per Sample for
    fields that cannot change mid-Run.

    ``None`` is a real answer and is not the same as zero. A machine with no
    NVIDIA driver has no peak VRAM to report, and recording ``0`` there would put
    a number in a Report that nobody measured.
    """
    pynvml = _nvml()
    if pynvml is None:
        return None

    try:
        count = pynvml.nvmlDeviceGetCount()
        if not count:
            return None
        # Device 0 rather than the largest card: this is sampled in a hot loop and
        # the Run is on whichever card LM Studio chose, which NVML does not tell
        # us. On a single-GPU machine — the case this is built for — they agree.
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
    except Exception as exc:  # noqa: BLE001 - telemetry must never fail a Run.
        log.debug("nvml_used_vram_failed", error=str(exc))
        return None


# --- CPU ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def _cpu_name() -> str:
    """Best-effort CPU model string. Cached; it cannot change at runtime."""
    if sys.platform == "win32":
        try:
            output = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if name := output.stdout.strip().splitlines():
                return name[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import platform

        return platform.processor() or "unknown"
    except Exception:  # noqa: BLE001 - cosmetic field only.
        return "unknown"


# --- public API --------------------------------------------------------------


def probe_hardware(settings: Settings | None = None) -> HardwareSnapshot:
    """Read current hardware state.

    Deliberately not cached: free VRAM changes as Models load and unload, and the
    Fit Estimator must see the value as it is right now, not as it was at boot.
    """
    settings = settings or get_settings()
    import platform

    gpus, nvml_error = _read_gpus()
    memory = psutil.virtual_memory()

    disk_path = str(settings.artifacts_dir.anchor or settings.artifacts_dir)
    try:
        usage = shutil.disk_usage(disk_path)
        free_disk, total_disk = usage.free, usage.total
    except OSError:
        free_disk, total_disk = 0, 0

    return HardwareSnapshot(
        gpus=gpus,
        cuda_available=bool(gpus),
        nvml_error=nvml_error,
        cpu_name=_cpu_name(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 0,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 0,
        total_ram_bytes=memory.total,
        available_ram_bytes=memory.available,
        free_disk_bytes=free_disk,
        total_disk_bytes=total_disk,
        disk_path=disk_path,
        ffmpeg_path=settings.resolve_ffmpeg() or "",
        platform=f"{platform.system()} {platform.release()}",
    )
