"""HTTP client for the LM Studio local server.

Design notes
------------
*Fallback ladder.* Model discovery tries the v1 REST API first, falls back to v0,
and finally to the ``lms`` CLI. Every ``ModelRecord`` records which surface
produced it, so a Comparison Report can state how its data was obtained instead of
silently degrading.

*Vision detection.* v1 exposes ``capabilities.vision`` as a boolean and the CLI's
``lms ls --json`` reports the same flag, so both are authoritative. v0 is the weak
link: it signals vision only through ``type == "vlm"`` and omits it from its
``capabilities`` array entirely, which is why v1 is preferred over it.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.errors import LMStudioApiError, LMStudioUnavailableError
from app.core.glossary import ApiSurface
from app.core.logging import get_logger
from app.lmstudio.schemas import (
    LmsCapabilities,
    LmsModelsResponseV0,
    LmsModelsResponseV1,
    LmsModelV0,
    LmsModelV1,
    ModelRecord,
)

log = get_logger(__name__)

#: Server probes must fail fast — the readiness endpoint is polled by the UI.
_PROBE_TIMEOUT_S = 3.0
#: Ordinary catalog/lifecycle calls.
_DEFAULT_TIMEOUT_S = 30.0


class LMStudioClient:
    """Async client. Construct per request, or reuse via ``async with``."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: httpx.AsyncClient | None = None

    # --- lifecycle -----------------------------------------------------------

    async def __aenter__(self) -> LMStudioClient:
        self._client = httpx.AsyncClient(
            base_url=self.settings.lmstudio_url,
            timeout=_DEFAULT_TIMEOUT_S,
            headers=self._headers(),
        )
        return self

    async def __aexit__(self, *_exc: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.settings.lmstudio_api_token:
            headers["Authorization"] = f"Bearer {self.settings.lmstudio_api_token}"
        return headers

    @property
    def http(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("LMStudioClient must be used as an async context manager.")
        return self._client

    async def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await self.http.request(method, path, **kwargs)
        except httpx.ConnectError as exc:
            raise LMStudioUnavailableError(
                f"Cannot reach LM Studio at {self.settings.lmstudio_url}.",
                remedy="Start LM Studio, or run 'lms server start'.",
            ) from exc
        except httpx.TimeoutException as exc:
            raise LMStudioUnavailableError(
                f"LM Studio timed out on {method} {path}.",
                remedy="Check whether a large model is still loading.",
            ) from exc

        if response.is_error:
            raise LMStudioApiError(
                f"LM Studio returned {response.status_code} for {method} {path}: "
                f"{response.text[:400]}"
            )
        return response

    # --- discovery -----------------------------------------------------------

    async def list_models(self) -> list[ModelRecord]:
        """Return every downloaded Model, normalised.

        Walks the fallback ladder: v1 REST, then v0 REST, then the ``lms`` CLI.
        Raises only if all three surfaces fail.

        Note that a *connection refused* must be caught here as well as an API
        error. A stopped LM Studio server is the single most likely reason to need
        the CLI fallback, so failing to catch it would defeat the entire ladder.
        """
        try:
            return await self._list_models_v1()
        except (LMStudioUnavailableError, LMStudioApiError, httpx.HTTPError) as exc:
            log.warning("lmstudio_v1_failed_falling_back", error=str(exc))

        try:
            return await self._list_models_v0()
        except (LMStudioUnavailableError, LMStudioApiError, httpx.HTTPError) as exc:
            log.warning("lmstudio_v0_failed_falling_back", error=str(exc))

        from app.lmstudio.cli import list_models_via_cli

        return await list_models_via_cli(self.settings)

    async def _list_models_v1(self) -> list[ModelRecord]:
        response = await self._request("GET", "/api/v1/models")
        payload = LmsModelsResponseV1.model_validate(response.json())
        return [_normalise_v1(entry) for entry in payload.models]

    async def _list_models_v0(self) -> list[ModelRecord]:
        response = await self._request("GET", "/api/v0/models")
        payload = LmsModelsResponseV0.model_validate(response.json())
        return [_normalise_v0(entry) for entry in payload.data]

    async def list_vision_models(self) -> list[ModelRecord]:
        """Only Models that can accept images.

        This is the gate for Comparison selection. Filtering here rather than in
        the UI means a non-vision Model cannot reach the runner by any path.
        """
        return [m for m in await self.list_models() if m.is_vision]

    async def get_model(self, key: str) -> ModelRecord | None:
        return next((m for m in await self.list_models() if m.key == key), None)

    # --- lifecycle: load / unload -------------------------------------------

    async def load_model(
        self,
        key: str,
        *,
        context_length: int | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        """Load a Model into memory.

        The orchestrator guarantees no other Model is resident when this is called.
        """
        body: dict[str, Any] = {"model": key}
        if context_length is not None:
            body["context_length"] = context_length
        if ttl_seconds is not None:
            body["ttl"] = ttl_seconds

        await self._request(
            "POST",
            "/api/v1/models/load",
            json=body,
            timeout=self.settings.model_load_timeout_s,
        )
        log.info("model_loaded", model=key, context_length=context_length)

    async def unload_model(self, key: str) -> int:
        """Unload every resident instance of a Model. Returns how many were freed.

        Unloading is **per instance, keyed on ``instance_id``**, not per Model.
        LM Studio lets the same Model be loaded repeatedly and names the copies
        ``key``, ``key:2``, ``key:3``; a request naming only the Model is
        rejected with ``missing_required_parameter``.

        This is worth spelling out because getting it wrong is silent. Sending
        ``{"model": key}`` returns 400, and if that error is swallowed as "it was
        already unloaded" the call appears to succeed while the weights stay
        resident — which is how three copies of a 2B model ended up holding 13 GB
        of a 16 GB card with the runner reporting itself idle.
        """
        record = await self.get_model(key)
        if record is None or not record.loaded_instance_ids:
            return 0

        freed = 0
        for instance_id in record.loaded_instance_ids:
            try:
                await self._request(
                    "POST", "/api/v1/models/unload", json={"instance_id": instance_id}
                )
                freed += 1
            except LMStudioApiError as exc:
                # A instance that expired between listing and unloading is fine;
                # anything else is logged loudly rather than hidden, because a
                # failed unload means VRAM is still held.
                log.warning("model_unload_failed", instance_id=instance_id, detail=str(exc))

        log.info("model_unloaded", model=key, instances=freed)
        return freed

    async def unload_all(self) -> int:
        """Ensure no Model is resident. Returns the number of instances freed.

        Called before every Run so a Model left loaded by the LM Studio GUI — or
        by a previous Run — cannot contend for VRAM and distort measurements.
        """
        freed = 0
        for record in await self.list_models():
            if record.is_loaded:
                freed += await self.unload_model(record.key)
        return freed

    async def wait_until_loaded(self, key: str, *, timeout_s: float | None = None) -> bool:
        """Poll until the Model reports as loaded, or time out."""
        deadline = asyncio.get_running_loop().time() + (
            timeout_s if timeout_s is not None else self.settings.model_load_timeout_s
        )
        delay = 0.5
        while asyncio.get_running_loop().time() < deadline:
            model = await self.get_model(key)
            if model is not None and model.is_loaded:
                return True
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 4.0)
        return False

    # --- lifecycle: download -------------------------------------------------

    async def start_download(self, key: str) -> dict[str, Any]:
        response = await self._request("POST", "/api/v1/models/download", json={"model": key})
        payload: dict[str, Any] = _safe_json(response)
        log.info("model_download_started", model=key)
        return payload

    # No download-progress method: `GET /api/v1/models/download/status` is
    # documented but 404s on the shipping build. Completion is detected by the
    # Model appearing in `list_models` instead.

    # --- probing -------------------------------------------------------------

    async def server_version(self) -> str:
        try:
            response = await self._request("GET", "/api/v1/models", timeout=_PROBE_TIMEOUT_S)
        except (LMStudioUnavailableError, LMStudioApiError):
            return ""
        return str(response.headers.get("x-lmstudio-version", "reachable"))


# --- normalisation -----------------------------------------------------------


def _reasoning(caps: LmsCapabilities | None) -> dict[str, Any]:
    """The ``reasoning`` capability block, or an empty one.

    LM Studio reports it as a nested object — ``{"allowed_options": ["off", "on"],
    "default": "on"}`` — and omits the key entirely for Models with no reasoning
    mode. Both shapes reach here, so neither is allowed to raise.
    """
    block = caps.reasoning if caps else None
    return block if isinstance(block, dict) else {}


def _normalise_v1(entry: LmsModelV1) -> ModelRecord:
    caps = entry.capabilities
    quant = entry.quantization
    variant = ""
    if entry.selected_variant and "@" in entry.selected_variant:
        variant = entry.selected_variant.split("@", 1)[1]

    loaded = entry.loaded_instances[0] if entry.loaded_instances else None

    return ModelRecord(
        key=entry.key,
        model_type=entry.type,
        variant=variant,
        display_name=entry.display_name or entry.key,
        publisher=entry.publisher,
        architecture=entry.architecture,
        quantization=quant.name if quant else "",
        bits_per_weight=quant.bits_per_weight if quant else None,
        params=entry.params_string or "",
        size_bytes=entry.size_bytes,
        max_context_length=entry.max_context_length,
        file_format=entry.format,
        is_vision=bool(caps and caps.vision),
        supports_tools=bool(caps and caps.trained_for_tool_use),
        reasoning_options=[str(option) for option in _reasoning(caps).get("allowed_options") or []],
        reasoning_default=str(_reasoning(caps).get("default") or ""),
        is_loaded=loaded is not None,
        loaded_context_length=(
            int(loaded.config.get("context_length", 0)) or None if loaded else None
        ),
        loaded_instance_ids=[instance.id or entry.key for instance in entry.loaded_instances],
        available_variants=entry.variants,
        is_downloaded=True,
        source=ApiSurface.REST_V1,
    )


def _normalise_v0(entry: LmsModelV0) -> ModelRecord:
    return ModelRecord(
        key=entry.id,
        model_type=entry.type,
        display_name=entry.id,
        publisher=entry.publisher,
        architecture=entry.arch,
        quantization=entry.quantization or "",
        max_context_length=entry.max_context_length,
        file_format=entry.compatibility_type,
        # v0's only vision signal is the model type.
        is_vision=entry.type == "vlm",
        supports_tools="tool_use" in entry.capabilities,
        is_loaded=entry.state == "loaded",
        # v0 reports a single load state rather than a list of instances, so the
        # best available instance id is the model id itself. A second copy loaded
        # through the GUI is invisible on this surface — one more reason v1 is
        # preferred and this path is only a fallback.
        loaded_instance_ids=[entry.id] if entry.state == "loaded" else [],
        is_downloaded=True,
        source=ApiSurface.REST_V0,
    )


def _safe_json(response: httpx.Response) -> dict[str, Any]:
    try:
        parsed = response.json()
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {"data": parsed}


# --- module-level helpers ----------------------------------------------------


async def probe_server(settings: Settings | None = None) -> tuple[bool, str]:
    """Cheap reachability check for the readiness endpoint. Never raises."""
    settings = settings or get_settings()
    url = f"{settings.lmstudio_url}/api/v1/models"
    try:
        async with httpx.AsyncClient(timeout=_PROBE_TIMEOUT_S) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        return False, f"unreachable at {settings.lmstudio_url} ({type(exc).__name__})"

    if response.is_error:
        return False, f"HTTP {response.status_code} from {url}"

    try:
        count = len(response.json().get("models", []))
    except (json.JSONDecodeError, AttributeError):
        count = 0
    return True, f"reachable at {settings.lmstudio_url} · {count} model(s)"
