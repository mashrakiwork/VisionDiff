"""Directory listing, so the import screen can offer a folder picker.

A browser cannot do this on its own, and that is the whole reason this endpoint
exists. ``<input type="file" webkitdirectory>`` and the File System Access API
both hand back file *handles* and a name — never the absolute path — because a
page has no business learning where things live on the machine viewing it. The
import API takes a path on disk, so neither can fill the field.

VisionDiff runs on the same machine as its user, which is the assumption that
already lets it read model files and delete them. Under that assumption, listing
directories for a picker is the honest way to fill a path field, and it is
strictly less capability than the app already has.

The surface is kept as narrow as the job needs:

* **Directory names only.** No files are listed, nothing is read, nothing is
  written, and no size or content ever leaves this module. A folder picker needs
  folders.
* **Hidden and system entries are skipped**, so a drive root reads as the places
  a person keeps things rather than as ``$Recycle.Bin`` and
  ``System Volume Information``.
* **One page, capped.** A directory with fifty thousand children would otherwise
  turn a click into a hang; past the cap the response says it was truncated and
  the path field is still there to type into.

The response is only reachable from the local frontend: CORS is pinned to
``localhost:5173`` rather than opened with a wildcard, so another site cannot
read it even though the port is listening.
"""

from __future__ import annotations

import os
import string
import sys
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.core.errors import PathNotBrowsableError
from app.core.logging import get_logger
from app.datasets.importer import GROUND_TRUTH_FILENAMES
from app.datasets.schema import IMAGES_DIRNAME

log = get_logger(__name__)

router = APIRouter(tags=["filesystem"])

#: Children returned for one directory. Enough that scrolling is rare and a
#: pathological directory cannot stall the picker.
MAX_ENTRIES = 500

#: Windows file attributes for hidden and system entries. ``os.stat`` exposes
#: these as ``st_file_attributes`` on Windows only.
_FILE_ATTRIBUTE_HIDDEN = 0x2
_FILE_ATTRIBUTE_SYSTEM = 0x4


class DirectoryEntry(BaseModel):
    name: str
    path: str
    #: Whether this folder looks like something the importer would accept — it
    #: holds an ``images/`` directory and a ground-truth file. A hint for the eye
    #: while browsing, never a verdict: **Check** is what actually validates, and
    #: it reads every row.
    looks_importable: bool


class DirectoryListing(BaseModel):
    #: Absolute path of the directory listed. Empty when showing the drive roots,
    #: which are not themselves a directory anyone is standing in.
    path: str
    #: The directory above, or empty at the top. Drives the "up" control.
    parent: str
    #: Drive letters on Windows, ``/`` and the home directory elsewhere. Always
    #: present, so the picker can jump out of a deep path in one click.
    roots: list[DirectoryEntry]
    entries: list[DirectoryEntry]
    #: True when the directory holds more children than were returned.
    truncated: bool


@router.get("/filesystem/directories", response_model=DirectoryListing)
def list_directories(
    path: Annotated[
        str, Query(max_length=4096, description="Absolute path. Home when empty.")
    ] = "",
) -> DirectoryListing:
    """Subdirectories of one directory, for the import screen's folder picker."""
    target = Path(path).expanduser() if path.strip() else Path.home()

    try:
        resolved = target.resolve()
    except OSError as exc:
        raise PathNotBrowsableError(f"'{target}' cannot be resolved: {exc}") from exc

    if not resolved.is_dir():
        raise PathNotBrowsableError(
            f"'{resolved}' is not a directory.",
            remedy="Pick a folder, or type the path directly.",
        )

    entries, truncated = _children(resolved)

    return DirectoryListing(
        path=str(resolved),
        # A drive root is its own parent on Windows, so comparing rather than
        # taking `.parent` blindly is what stops "up" looping in place.
        parent="" if resolved.parent == resolved else str(resolved.parent),
        roots=_roots(),
        entries=entries,
        truncated=truncated,
    )


def _children(directory: Path) -> tuple[list[DirectoryEntry], bool]:
    """Visible subdirectories, sorted, capped.

    Every entry is guarded individually. Iterating a real filesystem turns up
    directories that vanish between listing and stat, junctions that raise on
    resolution, and folders the user simply may not open — none of which is a
    reason to fail the whole listing.
    """
    found: list[DirectoryEntry] = []
    truncated = False

    try:
        with os.scandir(directory) as scan:
            for entry in scan:
                if len(found) >= MAX_ENTRIES:
                    truncated = True
                    break
                try:
                    if not entry.is_dir() or _is_hidden(entry):
                        continue
                    found.append(
                        DirectoryEntry(
                            name=entry.name,
                            path=entry.path,
                            looks_importable=_looks_importable(Path(entry.path)),
                        )
                    )
                except OSError:
                    continue
    except OSError as exc:
        raise PathNotBrowsableError(
            f"'{directory}' could not be opened: {exc.strerror or exc}",
            remedy="Choose a different folder, or type the path directly.",
        ) from exc

    found.sort(key=lambda item: item.name.casefold())
    return found, truncated


def _is_hidden(entry: os.DirEntry[str]) -> bool:
    if entry.name.startswith("."):
        return True
    attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
    return bool(attributes & (_FILE_ATTRIBUTE_HIDDEN | _FILE_ATTRIBUTE_SYSTEM))


def _looks_importable(directory: Path) -> bool:
    """Cheap shape check: an ``images/`` directory beside a ground-truth file.

    Two ``exists`` calls per candidate, so browsing a folder of a hundred stays
    instant. It says nothing about whether the rows inside are valid — that is
    what **Check** is for, and it reads every one of them.
    """
    try:
        if not (directory / IMAGES_DIRNAME).is_dir():
            return False
        return any((directory / name).is_file() for name in GROUND_TRUTH_FILENAMES)
    except OSError:
        return False


def _roots() -> list[DirectoryEntry]:
    """Where browsing can start: drives on Windows, ``/`` and home elsewhere.

    Home is listed on every platform, because it is where a person's data
    actually is and it saves several clicks from a drive root.
    """
    roots: list[DirectoryEntry] = []
    home = Path.home()

    if sys.platform == "win32":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            # `exists` on an empty optical or card drive can block for seconds;
            # this is the same check Explorer makes and it is cheap on a
            # disconnected letter.
            try:
                if drive.is_dir():
                    roots.append(
                        DirectoryEntry(name=f"{letter}:", path=str(drive), looks_importable=False)
                    )
            except OSError:
                continue
    else:
        roots.append(DirectoryEntry(name="/", path="/", looks_importable=False))

    roots.append(DirectoryEntry(name="Home", path=str(home), looks_importable=False))
    return roots
