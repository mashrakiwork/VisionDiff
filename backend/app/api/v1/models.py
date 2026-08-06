"""Model catalog: discovery, Fit Estimates, download and deletion.

Model keys contain slashes (``google/gemma-4-26b-a4b-qat``), so every path
parameter uses the ``:path`` converter. Keys are never used to build filesystem
paths here — deletion resolves its target through LM Studio and the containment
guards in ``app.lmstudio.cli``.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Query
from pydantic import BaseModel, ConfigDict

from app.core.errors import (
    ConfirmationRequiredError,
    InsufficientDiskError,
    ModelNotDeletableError,
    ModelNotFoundError,
)
from app.core.logging import get_logger
from app.hardware.fit_estimator import (
    FitEstimate,
    estimate_download_fit,
    estimate_fit,
    parse_params_billions,
)
from app.hardware.probe import probe_hardware
from app.lmstudio import cli
from app.lmstudio.client import LMStudioClient
from app.lmstudio.registry import RegistryModel, load_registry
from app.lmstudio.schemas import ModelRecord

log = get_logger(__name__)

router = APIRouter(tags=["models"])

_NS = ConfigDict(protected_namespaces=())


class ModelOut(BaseModel):
    model_config = _NS

    key: str
    qualified_key: str
    model_type: str
    variant: str
    display_name: str
    publisher: str
    architecture: str
    quantization: str
    bits_per_weight: int | None
    params: str
    params_billions: float
    size_bytes: int
    size_gb: float
    max_context_length: int
    file_format: str
    is_vision: bool
    supports_tools: bool
    is_loaded: bool
    loaded_context_length: int | None
    available_variants: list[str]
    source: str
    is_downloaded: bool
    is_deletable: bool
    not_deletable_reason: str
    family_name: str
    released: str
    license_name: str
    fit: dict[str, Any] | None = None

    @classmethod
    def from_record(cls, record: ModelRecord, fit: FitEstimate | None = None) -> ModelOut:
        return cls(
            key=record.key,
            qualified_key=record.qualified_key,
            model_type=record.model_type,
            variant=record.variant,
            display_name=record.display_name,
            publisher=record.publisher,
            architecture=record.architecture,
            quantization=record.quantization,
            bits_per_weight=record.bits_per_weight,
            params=record.params,
            params_billions=round(parse_params_billions(record.params), 2),
            size_bytes=record.size_bytes,
            size_gb=round(record.size_bytes / 1024**3, 2),
            max_context_length=record.max_context_length,
            file_format=record.file_format,
            is_vision=record.is_vision,
            supports_tools=record.supports_tools,
            is_loaded=record.is_loaded,
            loaded_context_length=record.loaded_context_length,
            available_variants=record.available_variants,
            source=record.source.value,
            is_downloaded=record.is_downloaded,
            is_deletable=record.is_deletable,
            not_deletable_reason=record.not_deletable_reason,
            family_name=record.family_name,
            released=record.released,
            license_name=record.license_name,
            fit=fit.to_dict() if fit else None,
        )


class ModelListOut(BaseModel):
    installed: list[ModelOut]
    available: list[ModelOut]
    installed_count: int
    vision_count: int
    excluded_embedding_count: int
    #: True when the catalog came from the CLI because the server was unreachable.
    degraded: bool = False


@router.get("/models", response_model=ModelListOut)
async def list_models(
    vision_only: Annotated[bool, Query(description="Only Models that can accept images.")] = False,
    include_fit: Annotated[
        bool,
        Query(
            description=(
                "Attach a Fit Estimate to each Model. Uses the fast analytical "
                "estimator; call /models/{key}/fit for the precise one."
            )
        ),
    ] = True,
    context_length: Annotated[int, Query(ge=512, le=1_048_576)] = 8192,
) -> ModelListOut:
    """The Model catalog: what is installed, and what is worth downloading.

    Embedding models are excluded outright. They convert text to vectors — they
    cannot chat and cannot see images, so they are not candidates for anything
    VisionDiff does and listing them is pure noise.

    Fit Estimates here are analytical rather than from ``lms load
    --estimate-only``: the CLI takes seconds per Model, which would make this
    screen unusable. The precise estimate is one request away and is what the
    pre-run and pre-download guards actually use.
    """
    async with LMStudioClient() as client:
        records = await client.list_models()

    degraded = any(r.source.value == "cli" for r in records)

    excluded = [r for r in records if r.is_embedding]
    records = [r for r in records if not r.is_embedding]
    vision_count = sum(1 for r in records if r.is_vision)

    # One CLI call enriches the whole catalog with on-disk paths, which is how
    # bundled models are detected. Absence is non-fatal.
    paths = await cli.list_model_paths()
    for record in records:
        if (raw_path := paths.get(record.key)) is not None:
            record.is_deletable, record.not_deletable_reason = cli.classify_location(raw_path)

    registry = load_registry()
    installed_keys = {r.key for r in records}

    for record in records:
        if entry := registry.by_key(record.key):
            record.family_name = entry.family_name
            record.released = entry.released
            record.license_name = entry.license_name

    available = [
        _record_from_registry(entry) for entry in registry.models if entry.key not in installed_keys
    ]

    # Captured before filtering: the UI subtracts the returned list length from
    # this to report how many text-only Models are being hidden.
    installed_count = len(records)

    if vision_only:
        records = [r for r in records if r.is_vision]

    hardware = probe_hardware() if include_fit else None

    async def with_fit(record: ModelRecord) -> ModelOut:
        fit = None
        if hardware is not None:
            fit = await estimate_fit(
                model_key=record.key,
                size_bytes=record.size_bytes,
                params_string=record.params,
                context_length=min(context_length, record.max_context_length or context_length),
                is_vision=record.is_vision,
                is_loaded=record.is_loaded,
                hardware=hardware,
                use_lmstudio_estimate=False,
            )
        return ModelOut.from_record(record, fit)

    return ModelListOut(
        installed=[await with_fit(r) for r in records],
        available=[await with_fit(r) for r in available],
        installed_count=installed_count,
        vision_count=vision_count,
        excluded_embedding_count=len(excluded),
        degraded=degraded,
    )


def _record_from_registry(entry: RegistryModel) -> ModelRecord:
    """Present a not-yet-downloaded registry entry as a Model.

    Every curated entry is vision-capable by construction — that is the entry
    criterion for the registry — so `is_vision` is true here without needing LM
    Studio to confirm it.

    The name is the family plus what LM Studio calls the size, which is usually
    but not always its parameter count: the card has to carry the same name
    before and after the download, or the same model reads as two.
    """
    publisher, _, _name = entry.key.partition("/")
    return ModelRecord(
        key=entry.key,
        display_name=f"{entry.family_name} {entry.display_size}".strip(),
        publisher=entry.publisher or publisher,
        params=entry.params,
        size_bytes=entry.download_bytes,
        is_vision=True,
        is_downloaded=False,
        is_deletable=False,
        not_deletable_reason="Not downloaded yet.",
        family_name=entry.family_name,
        released=entry.released,
        license_name=entry.license_name,
    )


@router.get("/models/{key:path}/fit")
async def get_model_fit(
    key: str,
    context_length: Annotated[int, Query(ge=512, le=1_048_576)] = 8192,
) -> dict[str, Any]:
    """Precise Fit Estimate for one Model.

    Consults LM Studio's architecture-aware estimator, so it is slow (seconds) but
    authoritative. This is what gates an actual Run.
    """
    async with LMStudioClient() as client:
        record = await client.get_model(key)

    if record is None:
        raise ModelNotFoundError(f"Model '{key}' is not downloaded.")

    fit = await estimate_fit(
        model_key=record.key,
        size_bytes=record.size_bytes,
        params_string=record.params,
        context_length=min(context_length, record.max_context_length or context_length),
        is_vision=record.is_vision,
        is_loaded=record.is_loaded,
        use_lmstudio_estimate=True,
    )
    return {"key": record.key, "context_length": context_length, **fit.to_dict()}


# --- download ----------------------------------------------------------------


class DownloadRequest(BaseModel):
    model_config = _NS

    key: str
    #: Expected size, used for the pre-flight disk check when known.
    size_bytes: int = 0


@router.post("/models/download")
async def start_download(request: Annotated[DownloadRequest, Body()]) -> dict[str, Any]:
    """Begin downloading a Model.

    Disk space is checked first: discovering a shortfall part-way through a 15 GB
    download wastes both bandwidth and the user's time.
    """
    if request.size_bytes:
        ok, detail = estimate_download_fit(request.size_bytes)
        if not ok:
            raise InsufficientDiskError(
                detail, remedy="Free disk space, or pick a smaller variant."
            )

    async with LMStudioClient() as client:
        result = await client.start_download(request.key)

    return {"key": request.key, "started": True, "result": result}


# NOTE: there is deliberately no download-progress endpoint.
#
# The LM Studio docs describe `GET /api/v1/models/download/status`, but it 404s
# on the shipping build (as do every variant of that path). Rather than expose an
# endpoint that always fails, the UI detects completion by watching for the Model
# to appear in the catalog, and points at LM Studio for the percentage.


# --- deletion ----------------------------------------------------------------


class DeletionPlanOut(BaseModel):
    model_config = _NS

    key: str
    path: str
    size_bytes: int
    size_gb: float
    is_directory: bool
    warning: str


@router.get("/models/{key:path}/deletion-plan", response_model=DeletionPlanOut)
async def get_deletion_plan(key: str) -> DeletionPlanOut:
    """What deleting this Model would remove.

    Always fetched and displayed before deletion: the exact path and byte count go
    in the confirmation dialog so a destructive action is never approved blind.
    """
    plan = await cli.plan_deletion(key)
    return DeletionPlanOut(
        key=plan.model_key,
        path=str(plan.path),
        size_bytes=plan.size_bytes,
        size_gb=round(plan.size_bytes / 1024**3, 2),
        is_directory=plan.is_directory,
        warning=(
            "This permanently removes the files from disk. The Model stays in the "
            "catalog and can be downloaded again."
        ),
    )


@router.delete("/models/{key:path}")
async def delete_model(
    key: str,
    confirm: Annotated[
        bool, Query(description="Must be true. Guards against accidental deletion.")
    ] = False,
) -> dict[str, Any]:
    """Delete a Model's files from disk.

    Requires ``confirm=true`` so that a stray DELETE cannot destroy 15 GB of
    weights. The path itself is resolved and containment-checked in
    ``app.lmstudio.cli``.
    """
    if not confirm:
        raise ConfirmationRequiredError(
            "Deletion requires explicit confirmation.",
            remedy="Re-send with ?confirm=true after showing the user the deletion plan.",
        )

    # Bundled models are part of the LM Studio installation. Refusing here with a
    # real explanation is much better than letting path resolution fail with a
    # 404 that reads like a bug.
    paths = await cli.list_model_paths()
    if (raw_path := paths.get(key)) is not None:
        deletable, reason = cli.classify_location(raw_path)
        if not deletable:
            raise ModelNotDeletableError(reason, remedy="This model can stay where it is.")

    async with LMStudioClient() as client:
        record = await client.get_model(key)
        if record is not None and record.is_loaded:
            # Deleting files out from under a loaded Model leaves LM Studio holding
            # handles to weights that no longer exist.
            await client.unload_model(key)

    plan = await cli.delete_model(key)
    return {
        "key": plan.model_key,
        "deleted": True,
        "path": str(plan.path),
        "freed_bytes": plan.size_bytes,
        "freed_gb": round(plan.size_bytes / 1024**3, 2),
    }


# --- lifecycle ---------------------------------------------------------------


@router.post("/models/unload-all")
async def unload_all() -> dict[str, Any]:
    """Unload every resident Model instance, freeing VRAM.

    Exposed because the LM Studio GUI can leave a Model loaded, which would
    contend for VRAM with a Run and distort every latency measurement.

    The count is of *instances*, not Models: LM Studio allows the same Model to
    be loaded several times, and each copy holds its own weights.
    """
    async with LMStudioClient() as client:
        before = [m.key for m in await client.list_models() if m.is_loaded]
        freed = await client.unload_all()

    return {"unloaded": before, "count": freed}
