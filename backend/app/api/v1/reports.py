"""Exporting a Comparison Report, and publishing one to simulated object storage.

Three export routes, one document. Each renders
:class:`~app.reporting.document.ReportDocument` — assembled once from stored rows
— into a different format, so the three files cannot disagree about what the
Comparison found.

**Exports read only.** No row is written and no file is left on disk. A download
is not a durable artefact and does not deserve a record.

**A publish does write.** It is the act that produces something with an address
someone else can be given, so it takes a version, an object key and an ETag, and
it is recorded. Deliberately not the same operation as a download, and
deliberately labelled ``simulated`` everywhere it surfaces — see
:mod:`app.reporting.cloud`.

**Rendered on demand rather than cached.** A Report is a pure function of rows
that do not change after a Comparison completes, so a cache would only ever save
the few hundred milliseconds it costs to re-derive — at the price of a second
copy that can go stale against a Run deleted afterwards. Re-rendering means the
file always describes the database as it is now, including a side that has since
been deleted.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, Query, Response
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.base import as_utc_iso, utcnow
from app.db.models import Report
from app.db.session import get_db
from app.reporting import build_report, render_csv, render_html
from app.reporting.cloud import (
    BUCKET,
    LocalObjectStore,
    display_uri,
    object_key,
    signed_path,
    verify,
)
from app.reporting.document import ReportDocument

log = get_logger(__name__)

router = APIRouter(tags=["reports"])

#: Extension and media type per export format, so a publish stores the same bytes
#: a download would have produced.
_FORMATS: dict[str, str] = {
    "html": "text/html; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}

#: ``inline`` lets the browser render the HTML in a tab, which is what a user
#: pressing "View report" wants; ``attachment`` puts it in Downloads. Chosen by
#: the caller rather than fixed, because both are legitimate uses of one file.
_DISPOSITIONS = {True: "attachment", False: "inline"}


@router.get(
    "/comparisons/{comparison_id}/report.html",
    response_class=Response,
    responses={200: {"content": {"text/html": {}}}},
)
async def report_html(
    comparison_id: str,
    download: Annotated[bool, Query(description="Force a download rather than rendering.")] = False,
    session: AsyncSession = Depends(get_db),
) -> Response:
    """One self-contained HTML file. No network calls, images embedded."""
    document = await build_report(session, comparison_id)
    body = render_html(document)
    log.info(
        "report_exported",
        comparison_id=comparison_id,
        format="html",
        bytes=len(body.encode("utf-8")),
    )
    return _file(body, "text/html; charset=utf-8", document, "html", download)


@router.get(
    "/comparisons/{comparison_id}/report.json",
    response_model=ReportDocument,
)
async def report_json(
    comparison_id: str,
    session: AsyncSession = Depends(get_db),
) -> ReportDocument:
    """The whole document as structured data.

    Returned as the model rather than as a file, so ``/docs`` documents its shape
    and a consumer gets a schema instead of an opaque download. The UI adds the
    filename when it saves it.
    """
    return await build_report(session, comparison_id)


@router.get(
    "/comparisons/{comparison_id}/report.csv",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
)
async def report_csv(
    comparison_id: str,
    session: AsyncSession = Depends(get_db),
) -> Response:
    """One row per Sample, both sides' answers side by side."""
    document = await build_report(session, comparison_id)
    body = render_csv(document)
    log.info(
        "report_exported", comparison_id=comparison_id, format="csv", rows=len(document.samples)
    )
    # Always an attachment: a browser asked to render CSV inline shows a wall of
    # comma-separated text, which is nobody's intent when they press Export.
    return _file(body, "text/csv; charset=utf-8", document, "csv", True)


def _file(
    body: str,
    media_type: str,
    document: ReportDocument,
    extension: Literal["html", "csv"],
    download: bool,
) -> Response:
    """Attach a filename a person can find again in a Downloads folder.

    Built from the Dataset slug and both Run handles — the same handles shown on
    the Runs page and in the Report's provenance — so a file six months old can
    be traced back to the measurements behind it. Model names are deliberately
    not in it: they contain slashes and colons, which are not filename material.
    """
    filename = f"{document.filename_stem()}.{extension}"
    return Response(
        content=body,
        media_type=media_type,
        headers={
            "Content-Disposition": f'{_DISPOSITIONS[download]}; filename="{filename}"',
            # A Report describes rows that can change — a side may be deleted
            # tomorrow — so it must never be served from a stale browser cache.
            "Cache-Control": "no-store",
        },
    )


# --- publishing ----------------------------------------------------------------


class PublishRequest(BaseModel):
    """Which rendering of the Report to publish. HTML is the shareable one."""

    export_format: Literal["html", "json", "csv"] = "html"


class PublicationOut(BaseModel):
    """One published object, in the shape a real put would describe it."""

    id: str
    comparison_id: str
    export_format: str
    #: Increments per Comparison and format. Carried in the key's path, so an
    #: object is immutable at its address and a prefix listing reads as history.
    version: int

    #: ``visiondiff-reports/{comparison_id}/v{n}/report.html``
    key: str
    #: The same key as an ``s3://`` address, which is how a key is normally quoted.
    uri: str
    #: MD5 of the body in quotes, exactly as S3 reports it for a single-part
    #: upload — so a client really could verify a download against it.
    etag: str
    size_bytes: int
    #: Relative, signed and time-limited. The browser joins it to its own origin.
    url: str
    uploaded_at: str | None

    #: Always true. Nothing here talks to a cloud, and the UI says so rather than
    #: letting a realistic key imply otherwise.
    simulated: bool = True
    bucket: str = BUCKET

    @classmethod
    def from_row(cls, row: Report) -> PublicationOut:
        return cls(
            id=row.id,
            comparison_id=row.comparison_id,
            export_format=row.export_format,
            version=row.version,
            key=row.cloud_key,
            uri=display_uri(row.cloud_key),
            etag=row.cloud_etag,
            size_bytes=row.file_size_bytes,
            # Re-signed on every read rather than stored: a URL persisted at
            # publish time would be expired by the time anyone listed it, which
            # is a worse lie than no URL at all.
            url=signed_path(row.cloud_key),
            uploaded_at=as_utc_iso(row.uploaded_at),
        )


class PublicationListOut(BaseModel):
    publications: list[PublicationOut]
    total: int


@router.post(
    "/comparisons/{comparison_id}/publish",
    response_model=PublicationOut,
    status_code=201,
)
async def publish_report(
    comparison_id: str,
    request: Annotated[PublishRequest, Body()] = PublishRequest(),
    session: AsyncSession = Depends(get_db),
) -> PublicationOut:
    """Render the Report and put it in the (simulated) object store.

    Each publish takes the next version rather than overwriting the last. Two
    publishes of one Comparison can differ — a Run may have been deleted between
    them, and the Report says so — and a key that changed underneath a link
    already shared would make the link a liar.
    """
    document = await build_report(session, comparison_id)
    body, _ = _render(document, request.export_format)
    encoded = body.encode("utf-8")

    previous = (
        await session.execute(
            select(func.count())
            .select_from(Report)
            .where(Report.comparison_id == comparison_id)
            .where(Report.export_format == request.export_format)
        )
    ).scalar_one()
    version = int(previous) + 1

    key = object_key(comparison_id, version, request.export_format)
    result = LocalObjectStore().put(key, encoded, version=version)

    row = Report(
        comparison_id=comparison_id,
        export_format=request.export_format,
        file_path=str(result.path),
        file_size_bytes=result.size_bytes,
        version=version,
        cloud_key=result.key,
        cloud_etag=result.etag,
        cloud_url=signed_path(result.key),
        uploaded_at=utcnow(),
    )
    session.add(row)
    await session.commit()

    log.info(
        "report_published",
        comparison_id=comparison_id,
        format=request.export_format,
        version=version,
        bytes=result.size_bytes,
        simulated=True,
    )
    return PublicationOut.from_row(row)


@router.get("/comparisons/{comparison_id}/publications", response_model=PublicationListOut)
async def list_publications(
    comparison_id: str, session: AsyncSession = Depends(get_db)
) -> PublicationListOut:
    """Every version published for this Comparison, newest first.

    Ordered by ``version`` as well as by time, because time alone is not a
    tiebreaker here: ``datetime.now`` has roughly 15 ms of resolution on Windows,
    and two publishes a few milliseconds apart really do land on the same
    timestamp — at which point SQLite returns them in whatever order it likes and
    v1 can appear above v2.
    """
    rows = list(
        (
            await session.execute(
                select(Report)
                .where(Report.comparison_id == comparison_id)
                .order_by(Report.created_at.desc(), Report.version.desc())
            )
        )
        .scalars()
        .all()
    )
    return PublicationListOut(
        publications=[PublicationOut.from_row(row) for row in rows], total=len(rows)
    )


@router.get("/cloud/object", response_class=Response)
async def read_object(
    key: Annotated[str, Query(description="Object key.")],
    expires: Annotated[str, Query(description="Unix timestamp the link stops working.")],
    signature: Annotated[str, Query(description="HMAC over the key and the expiry.")],
) -> Response:
    """Serve a published object through its simulated presigned URL.

    The signature and the expiry are checked for real, so the link behaves the
    way a presigned one does: hand-editing the key or the deadline fails, and
    waiting fifteen minutes fails. It is *not* a security boundary — this app is
    local and unauthenticated, and the same bytes are reachable from the export
    routes — but expiry is the property that actually matters when a URL is
    pasted somewhere and read a week later.
    """
    verify(key, expires, signature)
    body = LocalObjectStore().read(key)
    extension = key.rsplit(".", 1)[-1]
    return Response(
        content=body,
        media_type=_FORMATS.get(extension, "application/octet-stream"),
        headers={"Cache-Control": "no-store"},
    )


def _render(document: ReportDocument, export_format: str) -> tuple[str, str]:
    """One rendering and its media type, shared by download and publish."""
    if export_format == "html":
        return render_html(document), _FORMATS["html"]
    if export_format == "csv":
        return render_csv(document), _FORMATS["csv"]
    return document.model_dump_json(indent=2), _FORMATS["json"]
