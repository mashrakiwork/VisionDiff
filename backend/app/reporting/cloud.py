"""Publishing a Report to object storage. Simulated, and labelled as such.

VisionDiff runs entirely on one machine and has no cloud account, so this writes
to ``artifacts/cloud/`` instead of to S3. What it does *not* do is pretend
otherwise: every response carries ``simulated: true``, the UI badges it, and
nothing here fabricates a latency, a transfer rate or a progress percentage it
does not have.

**The shape is real even though the destination is not.** A put returns the same
four things a real one does — an object key, an ETag, a size and a URL with an
expiry — and each is computed the way S3 computes it rather than made up:

``key``
    ``visiondiff-reports/{comparison_id}/v{n}/report.{ext}``. The version is in
    the *path*, so an object is immutable at its key and a prefix listing reads
    as a history. That is deliberately not the same thing as S3 bucket
    versioning, which keeps one key and hands back an opaque ``VersionId``;
    saying so matters, because the two behave differently under deletion.

``etag``
    The MD5 of the body, hex, in quotes — which is exactly what S3 returns for a
    single-part upload, and therefore something a client could really verify a
    download against.

``url``
    Signed and time-limited, over a real HMAC of the key and the expiry. It is a
    *simulation of a presigned URL*, not a security boundary: the app is local
    and unauthenticated, and anyone who can reach the API can read the file
    anyway. What it demonstrates is that the link expires, which is the property
    that matters when one is pasted into a chat and read a week later.

**Swapping in boto3 is an adapter, not a rewrite.** :class:`ObjectStore` is the
whole surface — one method — and :class:`LocalObjectStore` is the only
implementation. A real one supplies ``put`` over ``client.put_object`` and reads
the ETag off the response instead of computing it.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol
from urllib.parse import urlencode

from app.core.config import Settings, get_settings
from app.core.errors import VisionDiffError
from app.core.logging import get_logger

log = get_logger(__name__)

#: The bucket a real deployment would write to. Part of the displayed key, so
#: what the UI shows is what an S3 console would show.
BUCKET = "visiondiff-reports"

#: How long a simulated presigned URL stays valid. Fifteen minutes is the AWS CLI
#: default, and short enough that the expiry is something a user can actually
#: observe rather than a number in a tooltip.
URL_TTL = timedelta(minutes=15)


#: Signing key for the simulated presigned URL.
#:
#: Derived from the artifacts directory rather than configured, because this is
#: not protecting anything: the app is local, unauthenticated, and serves the
#: same bytes over other routes. A configurable secret would imply a threat model
#: that does not exist here. What the signature buys is that a link cannot be
#: hand-edited to point at a different object or a later expiry, which is the
#: behaviour being demonstrated.
def _signing_key(settings: Settings) -> bytes:
    return hashlib.sha256(str(settings.artifacts_dir.resolve()).encode("utf-8")).digest()


class CloudObjectError(VisionDiffError):
    """A publish or a signed read could not be completed."""

    http_status = 400
    code = "cloud_object_error"


@dataclass(frozen=True, slots=True)
class PutResult:
    """What a put returns, in the shape a real one returns it."""

    key: str
    #: MD5 of the body in quotes, as S3 reports for a single-part upload.
    etag: str
    size_bytes: int
    version: int
    #: Where the bytes landed on this machine. Never shown as the object's
    #: address — that is ``key`` — but recorded so the file can be found.
    path: Path


class ObjectStore(Protocol):
    """The entire storage surface. One method, so a real backend is an adapter."""

    def put(self, key: str, body: bytes, *, version: int) -> PutResult: ...


class LocalObjectStore:
    """Writes objects under ``artifacts/cloud/``. **Simulated.**"""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @property
    def root(self) -> Path:
        return self._settings.artifacts_dir / "cloud"

    def put(self, key: str, body: bytes, *, version: int) -> PutResult:
        destination = self._resolve(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)

        # Not a security decision — the body is ours — so the hash is chosen to
        # match what S3 returns, which is what makes the ETag verifiable.
        digest = hashlib.md5(body, usedforsecurity=False).hexdigest()
        log.info("cloud_object_put", key=key, bytes=len(body), version=version, simulated=True)
        return PutResult(
            key=key,
            etag=f'"{digest}"',
            size_bytes=len(body),
            version=version,
            path=destination,
        )

    def read(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.is_file():
            raise CloudObjectError(
                f"No object at '{key}'.",
                remedy="It may have been deleted from artifacts/cloud/. Publish it again.",
            )
        return path.read_bytes()

    def _resolve(self, key: str) -> Path:
        """Turn an object key into a path, refusing to leave the cloud directory.

        The key is built from a Comparison id rather than from user input, but
        this is the join that touches the filesystem, so it re-checks containment
        rather than trusting where the key came from — the same rule the Dataset
        image route follows.
        """
        root = self.root.resolve()
        candidate = (root / key).resolve()
        if root != candidate and root not in candidate.parents:
            raise CloudObjectError(f"Object key {key!r} resolves outside the store.")
        return candidate


def object_key(comparison_id: str, version: int, extension: str) -> str:
    """``visiondiff-reports/{comparison_id}/v{n}/report.{ext}``."""
    return f"{BUCKET}/{comparison_id}/v{version}/report.{extension}"


def display_uri(key: str) -> str:
    """The key as an ``s3://`` address, which is how a key is normally quoted."""
    return f"s3://{key}"


def sign(key: str, settings: Settings | None = None, ttl: timedelta = URL_TTL) -> dict[str, str]:
    """Query parameters for a simulated presigned read of ``key``."""
    settings = settings or get_settings()
    expires = int((datetime.now(UTC) + ttl).timestamp())
    return {"expires": str(expires), "signature": _signature(key, expires, settings)}


def signed_path(key: str, settings: Settings | None = None) -> str:
    """A relative, time-limited URL for ``key``, ready to be made absolute.

    Relative because the absolute form depends on the host the API is reached
    on, which the server does not reliably know behind the frontend's dev proxy.
    The caller joins it to the origin the browser is already using.
    """
    query = urlencode({"key": key, **sign(key, settings)})
    return f"/api/v1/cloud/object?{query}"


def verify(key: str, expires: str, signature: str, settings: Settings | None = None) -> None:
    """Reject an expired or tampered link, saying which.

    The two failures are reported differently on purpose: an expired link is
    normal and re-signable, while a bad signature means the URL was edited and no
    amount of waiting fixes it.
    """
    settings = settings or get_settings()
    try:
        deadline = int(expires)
    except ValueError as exc:
        raise CloudObjectError("That link's expiry is malformed.") from exc

    if not hmac.compare_digest(signature, _signature(key, deadline, settings)):
        raise CloudObjectError(
            "That link's signature does not match the object it names.",
            remedy="Copy the presigned URL again from the report's publications.",
        )
    if datetime.now(UTC).timestamp() > deadline:
        raise CloudObjectError(
            "That presigned link has expired.",
            remedy="Copy a fresh one from the report's publications — they last 15 minutes.",
        )


def _signature(key: str, expires: int, settings: Settings) -> str:
    return hmac.new(_signing_key(settings), f"{key}|{expires}".encode(), hashlib.sha256).hexdigest()
