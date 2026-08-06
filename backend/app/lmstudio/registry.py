"""Model Registry: vision-capable models available for download.

The LM Studio catalog is not enumerable from the CLI or the REST API, so
VisionDiff ships its own list of vision models with verified ``lms get`` keys.

Two rules:

* **Vision only.** Accepting images is the entry criterion. A model that cannot
  see has no place in a tool that compares vision models.
* **Facts only.** Parameters, download size, publisher, release year, licence.
  No rankings or quality claims — which model wins on a given Dataset is the
  question VisionDiff answers, not something to assert in a config file.

The registry is a starting point, not a limit: any key or Hugging Face URL can be
downloaded, so a stale registry cannot block anyone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.core.config import PROJECT_ROOT
from app.core.logging import get_logger

log = get_logger(__name__)

REGISTRY_PATH = PROJECT_ROOT / "data" / "model_registry.yaml"


@dataclass(frozen=True, slots=True)
class RegistryModel:
    key: str
    params: str
    download_gb: float
    family_id: str
    family_name: str
    publisher: str
    released: str
    license_name: str
    #: What this size is *called*, when that is not its parameter count.
    #:
    #: Almost always empty, because a size and its name are the same string:
    #: ``Qwen3-VL`` plus ``8B`` is what LM Studio calls the model once it is on
    #: disk. Gemma 4 breaks that — ``google/gemma-4-e2b`` carries 5.1B weights
    #: and is named for the ~2B it activates per token — so a card built from the
    #: parameter count would read *Gemma 4 5.1B* before the download and *Gemma 4
    #: E2B* after it, which is one model wearing two names in one list.
    variant: str = ""

    @property
    def display_size(self) -> str:
        """The name LM Studio will use, which is not always the size."""
        return self.variant or self.params

    @property
    def download_bytes(self) -> int:
        return int(self.download_gb * 1024**3)


@dataclass(frozen=True, slots=True)
class Registry:
    models: list[RegistryModel] = field(default_factory=list)

    def by_key(self, key: str) -> RegistryModel | None:
        return next((m for m in self.models if m.key == key), None)


def _parse(raw: dict[str, Any]) -> Registry:
    """Build the registry, dropping anything that does not declare vision.

    Enforced rather than assumed. A family-level capability claim does not
    reliably hold per size — Gemma 3 advertises vision as a family feature, but
    only the 4B and larger variants carry the encoder — so each entry must assert
    it for itself, and an entry that does not is discarded loudly.
    """
    models: list[RegistryModel] = []

    for family in raw.get("families", []) or []:
        for entry in family.get("models", []) or []:
            key = entry.get("key", "")
            if entry.get("vision") is not True:
                log.error(
                    "registry_entry_rejected",
                    key=key,
                    reason="missing 'vision: true'; only image-capable models belong here",
                )
                continue

            models.append(
                RegistryModel(
                    key=key,
                    params=str(entry.get("params", "")),
                    variant=str(entry.get("variant", "")),
                    download_gb=float(entry.get("download_gb", 0.0)),
                    family_id=family.get("id", ""),
                    family_name=family.get("name", ""),
                    publisher=family.get("publisher", ""),
                    released=str(family.get("released", "")),
                    license_name=family.get("license", "unknown"),
                )
            )

    return Registry(models=models)


@lru_cache(maxsize=1)
def load_registry(path: Path | None = None) -> Registry:
    """Read and cache the registry.

    A missing or malformed registry degrades to an empty one rather than taking
    the app down: the Models screen still works from the installed catalog alone.
    """
    target = path or REGISTRY_PATH
    if not target.exists():
        log.warning("registry_missing", path=str(target))
        return Registry()

    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log.error("registry_unreadable", path=str(target), error=str(exc))
        return Registry()

    registry = _parse(raw)
    log.info("registry_loaded", models=len(registry.models))
    return registry
