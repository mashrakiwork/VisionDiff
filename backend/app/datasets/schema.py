"""What a Dataset on disk must look like to be loadable.

A Dataset directory holds exactly three things:

``manifest.yaml``
    Identity, version, licence and the content hash.
``samples.jsonl``
    One :class:`SampleRecord` per line, in evaluation order.
``images/``
    Every image referenced by a Sample.

Ground Truth is validated *against its Task Type* rather than accepted as free
JSON. A `counting` Sample whose Ground Truth is the string ``"three"`` cannot be
scored numerically, and the useful moment to discover that is at import — not
forty minutes into a Run, once the GPU time has already been spent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from app.core.glossary import TaskType

#: Filenames inside a Dataset directory. Fixed, not configurable: a Dataset is a
#: content-addressed artifact, and layout drift would break its hash for no gain.
MANIFEST_FILENAME = "manifest.yaml"
SAMPLES_FILENAME = "samples.jsonl"
IMAGES_DIRNAME = "images"

#: Bumped when the on-disk format changes in a way that invalidates existing
#: content hashes. Recorded in every manifest so a stale Dataset is detectable.
DATASET_FORMAT_VERSION = 1


class SampleRecord(BaseModel):
    """One Sample as authored in ``samples.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1, max_length=128)
    task_type: TaskType
    prompt: str = Field(min_length=1)

    #: Paths relative to the Dataset directory, e.g. ``images/ocr-0001.png``.
    images: list[str] = Field(min_length=1)

    #: SHA-256 of each image, parallel to ``images``. The loader verifies these:
    #: Ground Truth is worthless if the pixels it describes have been swapped out.
    image_sha256: list[str] = Field(default_factory=list)

    #: Shape is Task-Type-dependent — see :meth:`_check_ground_truth`.
    ground_truth: Any

    #: Options for ``vqa_mcq``. Meaningless for every other Task Type.
    choices: list[str] | None = None

    tags: list[str] = Field(default_factory=list)
    difficulty: str = ""

    @field_validator("images")
    @classmethod
    def _check_image_paths(cls, value: list[str]) -> list[str]:
        """Reject anything that could escape the Dataset directory.

        Sample paths are joined onto a directory and then read and served over
        HTTP, so an absolute path or a ``..`` segment is a file-disclosure bug
        waiting to happen. Refused here, and containment is re-checked where the
        join actually occurs.
        """
        cleaned: list[str] = []
        for raw in value:
            path = raw.replace("\\", "/").strip()
            if not path:
                raise ValueError("image path is empty")
            if path.startswith("/") or ":" in path.split("/")[0]:
                raise ValueError(f"image path must be relative to the dataset directory: {raw!r}")
            if any(part in ("..", "") for part in path.split("/")):
                raise ValueError(f"image path may not contain '..' or empty segments: {raw!r}")
            cleaned.append(path)
        return cleaned

    @model_validator(mode="after")
    def _check_hashes_align(self) -> Self:
        if self.image_sha256 and len(self.image_sha256) != len(self.images):
            raise ValueError(
                f"sample {self.sample_id}: {len(self.image_sha256)} image hashes for "
                f"{len(self.images)} images"
            )
        return self

    @model_validator(mode="after")
    def _check_ground_truth(self) -> Self:
        """Ground Truth must be a shape its Scorer can actually consume."""
        gt = self.ground_truth
        task = self.task_type
        where = f"sample {self.sample_id} ({task})"

        match task:
            case TaskType.OCR_TEXT:
                _require_text(gt, where)
            case TaskType.COUNTING:
                # bool is an int in Python, and `True` is never a count.
                if isinstance(gt, bool) or not isinstance(gt, int) or gt < 0:
                    raise ValueError(f"{where}: ground truth must be a non-negative integer")
            case TaskType.CHART_QA:
                if not isinstance(gt, int | float | str) or (
                    isinstance(gt, str) and not gt.strip()
                ):
                    raise ValueError(
                        f"{where}: ground truth must be a number or a non-empty string"
                    )
            case TaskType.DOC_VQA | TaskType.VQA_OPEN | TaskType.CAPTION:
                _require_text_or_alternatives(gt, where)
            case TaskType.VQA_MCQ:
                if not self.choices:
                    raise ValueError(
                        f"{where}: multiple choice requires a non-empty 'choices' list"
                    )
                _require_text(gt, where)
                if gt not in self.choices:
                    raise ValueError(f"{where}: ground truth {gt!r} is not one of the choices")
            case TaskType.JSON_EXTRACT:
                if not isinstance(gt, dict) or not gt:
                    raise ValueError(f"{where}: ground truth must be a non-empty JSON object")
            case TaskType.GROUNDING_BBOX:
                _require_bbox(gt, where)

        return self


def _require_text(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: ground truth must be a non-empty string")


def _require_text_or_alternatives(value: Any, where: str) -> None:
    """Accept a single answer, or a list of equally-correct answers.

    DocVQA-style datasets carry several human-authored answers per question, and
    collapsing them to one would score a correct model as wrong.
    """
    if isinstance(value, str):
        _require_text(value, where)
        return
    if isinstance(value, list) and value:
        for item in value:
            _require_text(item, where)
        return
    raise ValueError(f"{where}: ground truth must be a string, or a non-empty list of strings")


def _require_bbox(value: Any, where: str) -> None:
    """``[x0, y0, x1, y1]``, normalised to 0-1 so it is resolution-independent."""
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{where}: ground truth must be [x0, y0, x1, y1]")
    if not all(isinstance(n, int | float) and not isinstance(n, bool) for n in value):
        raise ValueError(f"{where}: bounding box coordinates must be numbers")
    if not all(0.0 <= float(n) <= 1.0 for n in value):
        raise ValueError(f"{where}: bounding box coordinates must be normalised to 0-1")
    if float(value[0]) >= float(value[2]) or float(value[1]) >= float(value[3]):
        raise ValueError(f"{where}: bounding box must have positive width and height")


class DatasetManifest(BaseModel):
    """``manifest.yaml``: what this Dataset is, and how to tell if it changed."""

    model_config = ConfigDict(extra="forbid")

    slug: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    version: str = Field(min_length=1, max_length=32)
    name: str = Field(min_length=1, max_length=256)
    description: str = ""

    #: Every Task Type present. A Dataset may mix them; each Sample is
    #: authoritative for itself, and this is the union, kept for filtering.
    task_types: list[TaskType] = Field(min_length=1)
    sample_count: int = Field(ge=1)

    license_name: str = Field(min_length=1, default="unknown")
    license_url: str = ""
    attribution: str = ""
    source_url: str = ""

    #: True for the Datasets VisionDiff generates; false for anything imported.
    builtin: bool = False

    #: How a built-in Dataset was produced, so it can be regenerated identically.
    generator: str = ""
    seed: int = 0

    format_version: int = DATASET_FORMAT_VERSION

    #: SHA-256 over the manifest identity and every Sample record, in order.
    #: Part of every Run Fingerprint: editing Ground Truth in place invalidates
    #: cached Runs rather than silently making two Runs incomparable.
    content_hash: str = ""

    #: Relative path to a representative image, used as the gallery tile.
    thumbnail: str = ""

    def identity_fields(self) -> dict[str, Any]:
        """The fields that participate in :func:`compute_content_hash`.

        ``content_hash`` and ``thumbnail`` are excluded: the first cannot hash
        itself, and the second is presentation, not content.
        """
        return {
            "slug": self.slug,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "task_types": sorted(str(t) for t in self.task_types),
            "sample_count": self.sample_count,
            "license_name": self.license_name,
            "license_url": self.license_url,
            "attribution": self.attribution,
            "source_url": self.source_url,
            "format_version": self.format_version,
        }


def compute_content_hash(manifest: DatasetManifest, samples: list[SampleRecord]) -> str:
    """Hash a Dataset's identity and its Samples, image bytes included.

    Sample order is part of the hash. Two Datasets with the same Samples in a
    different order produce different Runs — the discarded warm-up Sample is
    whichever one comes first — so they are not the same Dataset.
    """
    digest = hashlib.sha256()
    digest.update(_canonical_json(manifest.identity_fields()).encode("utf-8"))
    for sample in samples:
        digest.update(
            _canonical_json(sample.model_dump(mode="json", exclude_none=False)).encode("utf-8")
        )
    return digest.hexdigest()


def _canonical_json(payload: Any) -> str:
    """One byte-exact rendering per value, so hashes are stable across machines."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def describe_validation_error(exc: ValidationError) -> str:
    """Render the first Pydantic error as one sentence a person can act on.

    Pydantic's full report is a wall of JSON, and its per-error text carries
    scaffolding — a ``(root)`` location for whole-model validators, a ``Value
    error,`` prefix — that means nothing to whoever has to fix the file. The
    field and the reason are what they need; the rest they read from the file.
    """
    error = exc.errors()[0]
    message = str(error["msg"]).removeprefix("Value error, ")
    location = ".".join(str(part) for part in error["loc"])
    return f"{location}: {message}" if location else message


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks so a large image never lands in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
