"""Wire schemas for the LM Studio API, plus VisionDiff's normalised Model type.

Field shapes were captured from a live LM Studio instance rather than inferred
from the docs. Every model here is permissive (``extra="allow"``) so a new LM
Studio release that adds fields does not break the catalog.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.glossary import ApiSurface, FitVerdict

# ``model_`` is a protected namespace in Pydantic v2, but it is also the honest
# name for these fields in this domain. Disabling the guard is preferable to
# renaming every field to something evasive.
_MODEL_NS = ConfigDict(protected_namespaces=(), extra="allow")


class LmsQuantization(BaseModel):
    model_config = _MODEL_NS

    name: str = ""
    bits_per_weight: int | None = None


class LmsCapabilities(BaseModel):
    model_config = _MODEL_NS

    vision: bool = False
    trained_for_tool_use: bool = False
    reasoning: dict[str, Any] | None = None


class LmsLoadedInstance(BaseModel):
    model_config = _MODEL_NS

    id: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    remaining_ttl_seconds: float | None = None


class LmsModelV1(BaseModel):
    """One entry from ``GET /api/v1/models``."""

    model_config = _MODEL_NS

    key: str
    type: str = "llm"
    publisher: str = ""
    display_name: str = ""
    architecture: str = ""
    quantization: LmsQuantization | None = None
    size_bytes: int = 0
    params_string: str | None = None
    max_context_length: int = 0
    format: str = ""
    description: str | None = None
    capabilities: LmsCapabilities | None = None
    loaded_instances: list[LmsLoadedInstance] = Field(default_factory=list)
    variants: list[str] = Field(default_factory=list)
    selected_variant: str | None = None


class LmsModelsResponseV1(BaseModel):
    model_config = _MODEL_NS

    models: list[LmsModelV1] = Field(default_factory=list)


class LmsModelV0(BaseModel):
    """One entry from the legacy ``GET /api/v0/models``.

    Used only as a fallback. Note that v0 signals vision through ``type == "vlm"``
    and does *not* include it in its ``capabilities`` array, which is why v1 is
    strongly preferred.
    """

    model_config = _MODEL_NS

    id: str
    type: str = "llm"
    publisher: str = ""
    arch: str = ""
    quantization: str | None = None
    state: str = "not-loaded"
    max_context_length: int = 0
    compatibility_type: str = ""
    capabilities: list[str] = Field(default_factory=list)


class LmsModelsResponseV0(BaseModel):
    model_config = _MODEL_NS

    data: list[LmsModelV0] = Field(default_factory=list)


# --- VisionDiff's normalised domain type -------------------------------------


class ModelRecord(BaseModel):
    """A Model as VisionDiff understands it, independent of which API surface
    produced it."""

    model_config = _MODEL_NS

    key: str
    """Stable identity, e.g. ``google/gemma-4-26b-a4b-qat``."""

    model_type: str = "llm"
    """``llm`` | ``vlm`` | ``embedding``.

    Embedding models turn text into vectors; they cannot chat and cannot see
    images, so they are excluded from the catalog entirely rather than shown as
    ineligible clutter.
    """

    variant: str = ""
    """Selected quantisation variant, e.g. ``q4_0``. Empty when unversioned."""

    display_name: str = ""
    publisher: str = ""
    architecture: str = ""
    quantization: str = ""
    bits_per_weight: int | None = None
    params: str = ""
    size_bytes: int = 0
    max_context_length: int = 0
    file_format: str = ""

    is_vision: bool = False
    """Authoritative vision capability. Only vision Models may enter a Comparison."""

    supports_tools: bool = False

    reasoning_options: list[str] = Field(default_factory=list)
    """Reasoning settings this Model honours, e.g. ``["off", "on"]``. Empty when it
    has no reasoning mode at all.

    Recorded rather than acted on. LM Studio accepts ``reasoning_effort`` on the
    chat endpoint for *any* Model — a Model with no reasoning mode simply ignores
    it, verified against Qwen3-VL-2B — so this does not gate the request. It is
    here so a Report can say what the choice meant for the Model it was sent to.
    """

    reasoning_default: str = ""
    """What the Model does when no ``reasoning_effort`` is sent. Captured into the
    Run's environment, so a Run left on ``default`` still records what was in force."""

    is_loaded: bool = False
    loaded_context_length: int | None = None

    loaded_instance_ids: list[str] = Field(default_factory=list)
    """Every resident instance of this Model, by LM Studio's instance id.

    LM Studio permits the same Model to be loaded several times over and names
    the copies ``key``, ``key:2``, ``key:3``. Unloading is per *instance*, so the
    key alone is not enough to free the VRAM — see
    :meth:`app.lmstudio.client.LMStudioClient.unload_model`.
    """

    available_variants: list[str] = Field(default_factory=list)

    is_downloaded: bool = True
    """False for catalog entries that exist only in the curated registry."""

    is_deletable: bool = True
    """False for models VisionDiff must not remove.

    LM Studio ships bundled models under ``.lmstudio/.internal/bundled-models``.
    They are part of the installation rather than user downloads, and deleting
    them would break LM Studio itself.
    """

    not_deletable_reason: str = ""

    @property
    def is_embedding(self) -> bool:
        return self.model_type in {"embedding", "embeddings"}

    source: ApiSurface = ApiSurface.REST_V1
    """Which integration path produced this record. Surfaced in Reports."""

    # --- registry metadata, when this Model appears in it --------------------
    # Facts only: no tiers, rankings or quality claims.
    family_name: str = ""
    released: str = ""
    license_name: str = ""

    # Populated by the Fit Estimator, not by the LM Studio client.
    fit_verdict: FitVerdict = FitVerdict.UNKNOWN
    fit_detail: str = ""

    @property
    def qualified_key(self) -> str:
        """``key@variant`` — the form used in Fingerprints and Report provenance."""
        return f"{self.key}@{self.variant}" if self.variant else self.key
