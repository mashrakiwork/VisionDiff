"""Sample thumbnails, inlined as ``data:`` URIs.

An HTML Report has to open on a machine that has never seen this Dataset — years
later, with no server running and no network — so its images travel inside it.
That makes them a size problem rather than a fetch problem, and this module is
the budget.

Three decisions shape it:

**Thumbnails, not the images.** A Report is a record of a Comparison, not a copy
of the Dataset. 320 px on the longest edge is enough to see *what* the Sample was
and to tell a chart from an invoice; it is not enough to re-read the small print,
which is the Dataset's job and stays with the Dataset.

**Discordant Samples are embedded first.** When the budget runs out, what is lost
is Samples both Models answered the same way. The ones that carry the finding —
what the Candidate ``fixed`` and what it ``broke`` — are already in the file.

**The Dataset is checked before a single pixel is embedded.** If the directory on
disk no longer hashes to what the Comparison recorded, its images are *not* the
images that were measured, and embedding them would put a picture next to an
answer it did not produce. That case drops every thumbnail and says so on the
Report, rather than failing the export or, far worse, illustrating a Verdict with
the wrong pictures.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from app.core.config import Settings, get_settings
from app.core.errors import VisionDiffError
from app.core.logging import get_logger
from app.datasets.registry import find_package
from app.reporting.document import ReportDocument, ReportSample

log = get_logger(__name__)

#: Cell order when spending the budget. The first two are the Samples the two
#: Models disagreed on, which are the only ones carrying information about which
#: is better; ``both_fail`` comes next because it is where the Dataset is still
#: discriminating and neither Model has caught up.
_PRIORITY = ("broke", "fixed", "both_fail", "both_pass")

#: WebP at this quality is roughly a fifth of the equivalent PNG on the flat,
#: hard-edged synthetic images this tool generates, and every browser that can
#: open a `data:` URI can decode it.
_WEBP_QUALITY = 80


@dataclass(slots=True)
class ThumbnailSet:
    """The embedded images, and an honest account of what was left out."""

    #: Sample id → ``data:image/webp;base64,…``. Absent means "not embedded",
    #: which the Report renders as a placeholder rather than a broken image.
    by_sample: dict[str, str] = field(default_factory=dict)
    embedded: int = 0
    #: Dropped because the budget was exhausted. Recoverable by raising
    #: ``VD_REPORT_IMAGE_BUDGET_MB`` and exporting again.
    over_budget: int = 0
    #: Could not be read or decoded at all. A missing file, or one Pillow refuses.
    unreadable: int = 0
    bytes_used: int = 0
    #: Why no image was embedded, when that is a statement rather than a budget.
    #: Empty on the normal path. Rendered verbatim on the Report.
    blocked_reason: str = ""

    @property
    def missing(self) -> int:
        return self.over_budget + self.unreadable


def build_thumbnails(document: ReportDocument, settings: Settings | None = None) -> ThumbnailSet:
    """Encode as many Sample thumbnails as the budget allows, most useful first."""
    settings = settings or get_settings()
    budget = int(settings.report_image_budget_mb * 1024 * 1024)
    result = ThumbnailSet()

    if budget == 0:
        result.blocked_reason = "Image embedding is switched off for this installation."
        return result

    try:
        package = find_package(document.dataset.slug, settings)
    except VisionDiffError as exc:
        # A Dataset can be deleted, renamed or replaced after a Comparison ran.
        # The Verdict survives that — it is about measurements already taken —
        # so the Report is built without pictures rather than not at all.
        result.blocked_reason = f"Sample images are unavailable: {exc.message}"
        log.info("report_images_unavailable", slug=document.dataset.slug, reason=exc.message)
        return result

    if package.manifest.content_hash != document.dataset.content_hash:
        result.blocked_reason = (
            f"The dataset directory '{document.dataset.slug}' no longer matches the content "
            f"hash recorded for this comparison, so its images are not the images that were "
            f"measured. None have been embedded."
        )
        log.warning(
            "report_images_hash_mismatch",
            slug=document.dataset.slug,
            recorded=document.dataset.content_hash[:12],
            on_disk=package.manifest.content_hash[:12],
        )
        return result

    max_edge = settings.report_image_max_edge_px
    for sample in _in_priority_order(document):
        if not sample.images:
            continue
        try:
            source = package.image_path(sample.images[0])
            encoded = _encode(source.read_bytes(), max_edge)
        except (VisionDiffError, OSError, UnidentifiedImageError, ValueError):
            result.unreadable += 1
            continue

        if result.bytes_used + len(encoded) > budget:
            result.over_budget += 1
            continue

        result.by_sample[sample.sample_id] = encoded
        result.bytes_used += len(encoded)
        result.embedded += 1

    log.info(
        "report_images_embedded",
        slug=document.dataset.slug,
        embedded=result.embedded,
        over_budget=result.over_budget,
        unreadable=result.unreadable,
        mb=round(result.bytes_used / 1024**2, 2),
    )
    return result


def _in_priority_order(document: ReportDocument) -> list[ReportSample]:
    """Samples ordered by how much their picture is worth, not by ordinal."""
    return sorted(
        document.samples,
        key=lambda sample: (
            _PRIORITY.index(sample.transition)
            if sample.transition in _PRIORITY
            else len(_PRIORITY),
            sample.ordinal,
        ),
    )


def _encode(raw: bytes, max_edge: int) -> str:
    """One image as a ``data:`` URI, downscaled and re-encoded as WebP.

    Re-encoded rather than passed through even when the source is already small:
    the point is a predictable ceiling per Sample, and a source PNG that happens
    to be 900 KB would otherwise consume the whole budget on its own.
    """
    with Image.open(BytesIO(raw)) as image:
        # Flattened onto RGB: WebP can carry alpha, but a Report is read on a
        # dark page and a transparent background would render as a hole.
        converted = image.convert("RGB")
        converted.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

        buffer = BytesIO()
        converted.save(buffer, format="WEBP", quality=_WEBP_QUALITY, method=6)

    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{payload}"
