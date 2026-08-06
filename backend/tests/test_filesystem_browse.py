"""The folder picker's directory listing.

Against real directories, because every interesting case here is a property of a
real filesystem: an entry that is a file rather than a folder, a name that should
stay hidden, a path that does not exist. A mocked ``scandir`` would assert that
the code agrees with the mock.

What this endpoint must never do is as important as what it does. It returns
directory *names*; it never lists files, never reads one, and never writes
anything. The assertions below pin that.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.api.v1.filesystem import MAX_ENTRIES, list_directories
from app.core.errors import PathNotBrowsableError
from app.datasets.schema import IMAGES_DIRNAME


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A directory holding one of each thing the picker has to cope with."""
    (tmp_path / "alpha").mkdir()
    (tmp_path / "Beta").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("not a directory", encoding="utf-8")

    importable = tmp_path / "importable"
    (importable / IMAGES_DIRNAME).mkdir(parents=True)
    (importable / "ground_truth.jsonl").write_text("{}\n", encoding="utf-8")

    # Half a dataset: images but no ground truth. Must not be flagged.
    partial = tmp_path / "partial"
    (partial / IMAGES_DIRNAME).mkdir(parents=True)

    return tmp_path


def names(path: Path) -> list[str]:
    return [entry.name for entry in list_directories(str(path)).entries]


def test_only_directories_are_listed(tree: Path) -> None:
    """A folder picker offers folders. Files are not its business."""
    assert "notes.txt" not in names(tree)


def test_dotted_entries_are_hidden(tree: Path) -> None:
    assert ".hidden" not in names(tree)


def test_entries_sort_case_insensitively(tree: Path) -> None:
    """`Beta` after `alpha`, not before it.

    A case-sensitive sort puts every capitalised folder in a block above the
    lowercase ones, which reads as two lists rather than one.
    """
    assert names(tree) == ["alpha", "Beta", "importable", "partial"]


def test_an_importable_folder_is_flagged(tree: Path) -> None:
    """The hint that makes browsing worth doing at all."""
    flagged = {entry.name: entry.looks_importable for entry in list_directories(str(tree)).entries}
    assert flagged["importable"]
    # Images without ground truth is not importable, and claiming otherwise would
    # send someone into a Check that fails for a reason the picker implied was fine.
    assert not flagged["partial"]
    assert not flagged["alpha"]


def test_the_parent_is_offered(tree: Path) -> None:
    assert list_directories(str(tree)).parent == str(tree.parent)


def test_a_root_has_no_parent(tree: Path) -> None:
    """`Path.parent` of a root is the root itself, so "up" would loop in place."""
    root = Path(tree.anchor)
    assert list_directories(str(root)).parent == ""


def test_roots_are_always_offered(tree: Path) -> None:
    """One click out of a deep path, from anywhere."""
    listing = list_directories(str(tree))
    assert listing.roots
    assert any(entry.name == "Home" for entry in listing.roots)


def test_an_empty_path_lists_the_home_directory() -> None:
    assert list_directories("").path == str(Path.home().resolve())


def test_a_missing_path_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PathNotBrowsableError):
        list_directories(str(tmp_path / "nowhere"))


def test_a_file_is_refused(tree: Path) -> None:
    """Pointing at a file is a mistake worth naming rather than an empty list."""
    with pytest.raises(PathNotBrowsableError):
        list_directories(str(tree / "notes.txt"))


def test_a_large_directory_is_capped_and_says_so(tmp_path: Path) -> None:
    """A directory with more children than the cap must not stall the picker."""
    for index in range(MAX_ENTRIES + 10):
        (tmp_path / f"dir-{index:04d}").mkdir()

    listing = list_directories(str(tmp_path))
    assert len(listing.entries) == MAX_ENTRIES
    assert listing.truncated


def test_nothing_is_written(tree: Path) -> None:
    """The listing is a read. Browsing must not leave a trace on disk."""
    before = sorted(p.name for p in tree.iterdir())
    list_directories(str(tree))
    assert sorted(p.name for p in tree.iterdir()) == before
