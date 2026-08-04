"""Drawing primitives shared by the built-in Dataset generators.

Two constraints shape everything here.

**Determinism.** Every pixel must be reproducible from a seed alone, on any
machine. That rules out system fonts (present on one box, absent on another) and
rules out any randomness that is not drawn from the passed-in RNG. The font is
the one bundled with Pillow, so the same seed produces the same bytes for
everyone.

**Difficulty that is real but not unfair.** Noise, rotation and low contrast are
what separate a Model that reads text from one that guesses it, so they are
applied — but always within limits where a human reads the image correctly every
time. A Sample nobody can answer measures nothing.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

#: Pillow bundles Aileron and returns it from ``load_default(size=…)``. Using it
#: rather than a system font is what makes generated Datasets byte-identical
#: across machines — see the module docstring.
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}

RGB = tuple[int, int, int]


def font(size: int) -> ImageFont.FreeTypeFont:
    """A scalable font, cached by size.

    Pillow's ``load_default()`` returns a bitmap font when called without a size
    and a real scalable one when called with it. The size argument is therefore
    load-bearing, not cosmetic.
    """
    key = (size, False)
    if key not in _FONT_CACHE:
        loaded = ImageFont.load_default(size=size)
        if not isinstance(loaded, ImageFont.FreeTypeFont):  # pragma: no cover - needs FreeType
            raise RuntimeError(
                "Pillow was built without FreeType, so dataset images cannot be rendered. "
                "Reinstall Pillow from a wheel rather than from source."
            )
        _FONT_CACHE[key] = loaded
    return _FONT_CACHE[key]


def text_width(draw: ImageDraw.ImageDraw, text: str, size: int, *, bold: bool = False) -> float:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font(size), stroke_width=1 if bold else 0)
    return right - left


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int,
    fill: RGB,
    *,
    bold: bool = False,
    anchor: str = "la",
) -> None:
    """Write text.

    Weight is simulated with a stroke because the bundled font ships in a single
    weight; a real bold face would be a system font, and system fonts are exactly
    what breaks cross-machine reproducibility.

    Non-ASCII is refused rather than drawn. Aileron has no ``€`` or ``£`` glyph,
    and Pillow renders a missing glyph as an empty box — which produced Samples
    whose Ground Truth contained a character that was not on the image, and which
    no Model could ever have answered correctly.
    """
    if not text.isascii():
        raise ValueError(
            f"{text!r} contains characters outside ASCII; the bundled font would "
            "render them as empty boxes"
        )
    draw.text(
        xy,
        text,
        font=font(size),
        fill=fill,
        anchor=anchor,
        stroke_width=1 if bold else 0,
        stroke_fill=fill,
    )


def paper(width: int, height: int, rng: random.Random, *, tint: int = 246) -> Image.Image:
    """A sheet with a faint, uneven tone, rather than a flat white rectangle.

    Uniform white is easier for a Model than any real photograph or scan, and a
    Dataset where every background is identical rewards a Model for learning the
    background.
    """
    base = rng.randint(tint - 6, tint + 6)
    image = Image.new("RGB", (width, height), (base, base, max(0, base - 2)))
    return _blend_noise(image, rng, amount=6, tile=48)


def _blend_noise(image: Image.Image, rng: random.Random, *, amount: int, tile: int) -> Image.Image:
    """Overlay smooth low-frequency noise.

    Generated as a small tile and scaled up rather than per-pixel: a 1024 by 1024
    Python loop would take longer than the rest of the generator put together,
    and the smooth result looks more like uneven lighting than like static.
    """
    if amount <= 0:
        return image

    noise = Image.frombytes("L", (tile, tile), rng.randbytes(tile * tile))
    noise = noise.resize(image.size, Image.Resampling.BILINEAR).filter(
        ImageFilter.GaussianBlur(radius=1.2)
    )
    grey = noise.point(lambda value: int((value - 128) * amount / 128) + 128)
    return Image.blend(image, Image.merge("RGB", (grey, grey, grey)), alpha=0.10)


def speckle(image: Image.Image, rng: random.Random, *, amount: int) -> Image.Image:
    """High-frequency sensor-style grain, applied on top of the smooth noise."""
    if amount <= 0:
        return image
    width, height = image.size
    tile = max(16, min(width, height) // 4)
    noise = Image.frombytes("L", (tile, tile), rng.randbytes(tile * tile))
    noise = noise.resize((width, height), Image.Resampling.NEAREST)
    grey = noise.point(lambda value: int((value - 128) * amount / 128) + 128)
    return Image.blend(image, Image.merge("RGB", (grey, grey, grey)), alpha=0.08)


def rotate(image: Image.Image, degrees: float, fill: RGB) -> Image.Image:
    """Rotate about the centre, keeping the frame size and filling the corners.

    Kept to a few degrees: a scan is never perfectly square, but a Dataset of
    heavily rotated images would measure orientation robustness, which is a
    different question from the one each Dataset is asking.
    """
    if abs(degrees) < 0.05:
        return image
    return image.rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=fill)


def difficulty_for(index: int) -> str:
    """Spread Samples evenly across three difficulty bands.

    Assigned by position rather than at random so every Dataset has exactly the
    same mix, and so a Comparison's per-difficulty breakdown is not itself noisy.
    """
    return ("easy", "medium", "hard")[index % 3]


#: Ink colours, dark enough to stay legible after noise and rotation.
INK: tuple[RGB, ...] = (
    (26, 28, 34),
    (34, 30, 28),
    (24, 34, 44),
    (40, 34, 30),
)

#: Named colours for the counting Dataset. Chosen to be unambiguous when written
#: in a prompt: no "teal" versus "cyan" arguments, and no two that read alike
#: for the most common form of colour blindness.
COUNT_COLORS: dict[str, RGB] = {
    "red": (206, 54, 46),
    "blue": (44, 96, 200),
    "green": (36, 140, 72),
    "yellow": (226, 178, 32),
    "purple": (126, 66, 178),
    "black": (32, 32, 36),
}
