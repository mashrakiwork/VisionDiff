"""Hardware inventory endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.hardware.probe import probe_hardware

router = APIRouter(tags=["hardware"])


class GpuOut(BaseModel):
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    used_vram_gb: float
    driver_version: str
    compute_capability: str
    temperature_c: int | None = None
    utilization_percent: int | None = None


class HardwareOut(BaseModel):
    gpus: list[GpuOut]
    cuda_available: bool
    nvml_error: str
    cpu_name: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    free_disk_gb: float
    total_disk_gb: float
    disk_path: str
    ffmpeg_path: str
    platform: str


@router.get("/hardware", response_model=HardwareOut)
async def get_hardware() -> HardwareOut:
    """Current hardware state.

    Not cached: free VRAM changes as Models load and unload, and the UI polls this
    to show live headroom while a Run is in progress.
    """
    snapshot = probe_hardware()
    return HardwareOut(
        gpus=[
            GpuOut(
                index=g.index,
                name=g.name,
                total_vram_gb=round(g.total_vram_bytes / 1024**3, 2),
                free_vram_gb=round(g.free_vram_bytes / 1024**3, 2),
                used_vram_gb=round(g.used_vram_bytes / 1024**3, 2),
                driver_version=g.driver_version,
                compute_capability=g.compute_capability,
                temperature_c=g.temperature_c,
                utilization_percent=g.utilization_percent,
            )
            for g in snapshot.gpus
        ],
        cuda_available=snapshot.cuda_available,
        nvml_error=snapshot.nvml_error,
        cpu_name=snapshot.cpu_name,
        cpu_physical_cores=snapshot.cpu_physical_cores,
        cpu_logical_cores=snapshot.cpu_logical_cores,
        total_ram_gb=round(snapshot.total_ram_bytes / 1024**3, 1),
        available_ram_gb=round(snapshot.available_ram_bytes / 1024**3, 1),
        free_disk_gb=round(snapshot.free_disk_bytes / 1024**3, 1),
        total_disk_gb=round(snapshot.total_disk_bytes / 1024**3, 1),
        disk_path=snapshot.disk_path,
        ffmpeg_path=snapshot.ffmpeg_path,
        platform=snapshot.platform,
    )
