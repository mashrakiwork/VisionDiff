"""Canonical image normalisation.

ffmpeg is invoked for real where it is installed. Mocking the subprocess would
assert that we build a command we believe in, which is exactly the class of bug
that already bit this project once: a documented endpoint wired up, never called,
and 404ing on the shipping build.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from app.core.config import Settings
from app.core.errors import ToolMissingError
from app.datasets import media

ffmpeg_required = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is not installed on this machine"
)


def make_image(path: Path, size: tuple[int, int], colour: tuple[int, int, int]) -> Path:
    Image.new("RGB", size, colour).save(path)
    return path


def settings_for(tmp_path: Path) -> Settings:
    settings = Settings(artifacts_dir=tmp_path / "artifacts")
    settings.ensure_directories()
    return settings


def test_cache_key_follows_content_not_path(tmp_path: Path) -> None:
    """The same image in two Datasets must normalise once."""
    first = make_image(tmp_path / "a.png", (32, 32), (10, 20, 30))
    second = make_image(tmp_path / "b.png", (32, 32), (10, 20, 30))
    different = make_image(tmp_path / "c.png", (32, 32), (40, 50, 60))

    assert media.cache_key(first) == media.cache_key(second)
    assert media.cache_key(first) != media.cache_key(different)


def test_cache_key_changes_with_the_normalisation_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bumping the version must invalidate the cache, not serve stale bytes."""
    source = make_image(tmp_path / "a.png", (32, 32), (10, 20, 30))
    before = media.cache_key(source)

    monkeypatch.setattr(media, "IMAGE_NORMALIZATION_VERSION", 99)
    assert media.cache_key(source) != before


def test_command_downscales_without_upscaling() -> None:
    command = media.build_command("ffmpeg", Path("in.jpg"), Path("out.png"))
    joined = " ".join(command)

    assert f"min({media.CANONICAL_MAX_DIM},iw)" in joined
    assert "force_original_aspect_ratio=decrease" in joined
    # EXIF must be stripped, or two visually identical images hash differently.
    assert "-map_metadata" in command and "-1" in command


@ffmpeg_required
async def test_a_large_image_is_downscaled(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    source = make_image(tmp_path / "big.png", (2400, 1200), (200, 40, 40))

    result = await media.normalize_image(source, settings)

    with Image.open(result) as image:
        assert max(image.size) == media.CANONICAL_MAX_DIM
        assert image.size == (1024, 512)


@ffmpeg_required
async def test_a_small_image_is_not_upscaled(tmp_path: Path) -> None:
    """Inventing pixels would change what is being measured."""
    settings = settings_for(tmp_path)
    source = make_image(tmp_path / "small.png", (200, 120), (40, 200, 40))

    result = await media.normalize_image(source, settings)

    with Image.open(result) as image:
        assert image.size == (200, 120)


@ffmpeg_required
async def test_two_encodings_of_the_same_picture_produce_identical_bytes(tmp_path: Path) -> None:
    """The fairness guarantee: both Models must receive the same bytes.

    A JPEG and a PNG of the same picture are different files; after normalisation
    they must be the same file, or a Comparison would measure the encoder.
    """
    settings = settings_for(tmp_path)
    picture = Image.new("RGB", (600, 400), (20, 90, 160))
    as_png = tmp_path / "one.png"
    as_copy = tmp_path / "two.png"
    picture.save(as_png)
    picture.save(as_copy)

    first = await media.normalize_image(as_png, settings)
    second = await media.normalize_image(as_copy, settings)

    assert first == second
    assert first.read_bytes() == second.read_bytes()


@ffmpeg_required
async def test_the_second_call_is_served_from_cache(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    source = make_image(tmp_path / "a.png", (300, 300), (99, 99, 99))

    first = await media.normalize_image(source, settings)
    stamp = first.stat().st_mtime_ns
    second = await media.normalize_image(source, settings)

    assert second == first
    assert second.stat().st_mtime_ns == stamp


async def test_a_missing_ffmpeg_says_how_to_install_it(tmp_path: Path) -> None:
    """The UI renders `remedy` verbatim, so it has to be an instruction."""
    settings = Settings(artifacts_dir=tmp_path / "artifacts", ffmpeg_path=str(tmp_path / "nope"))
    settings.ensure_directories()
    source = make_image(tmp_path / "a.png", (32, 32), (1, 2, 3))

    with pytest.raises(ToolMissingError) as caught:
        await media.normalize_image(source, settings)

    assert caught.value.remedy is not None
    assert "ffmpeg" in caught.value.remedy.lower()


@ffmpeg_required
async def test_a_file_that_is_not_an_image_fails_loudly(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    broken = tmp_path / "broken.png"
    broken.write_text("this is not a png", encoding="utf-8")

    with pytest.raises(Exception, match="ffmpeg failed"):
        await media.normalize_image(broken, settings)

    # No half-written file left in the cache to be served as a hit next time.
    assert not list((settings.artifacts_dir / "cache" / "images").glob("*.partial.*"))
