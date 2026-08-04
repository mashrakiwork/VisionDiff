"""``ocr-mini`` — transcribe a short string of text exactly.

The simplest question a vision model can be asked, and the one where degradation
shows up first: a quantised vision encoder that still describes an image
correctly will often start dropping or inventing characters here. Strings are
built from confusable alphanumerics on purpose — ``0``/``O``, ``1``/``I``,
``5``/``S``, ``8``/``B`` — because a transcription task where every character is
unambiguous does not distinguish reading from guessing.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from app.core.glossary import TaskType
from app.datasets.builtin import canvas
from app.datasets.builtin.spec import DatasetSpec, GeneratedSample

WIDTH, HEIGHT = 640, 360

PROMPT = (
    "Transcribe the text shown in this image, exactly as it appears. "
    "Reply with the text only, and nothing else."
)

_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_DIGITS = "0123456789"

_SIGN_WORDS = (
    "EXIT ONLY",
    "PLATFORM 4B",
    "LOADING BAY",
    "STAFF ONLY",
    "GATE C12",
    "NO ENTRY",
    "FIRE DOOR",
    "BAY 07",
    "DOCK 3A",
    "SUITE 210",
)


def _plate(rng: random.Random) -> str:
    """A registration plate: two letters, four digits, one letter."""
    letters = "".join(rng.choice(_LETTERS) for _ in range(2))
    digits = "".join(rng.choice(_DIGITS) for _ in range(4))
    return f"{letters}-{digits}-{rng.choice(_LETTERS)}"


def _serial(rng: random.Random) -> str:
    block = "".join(rng.choice(_DIGITS) for _ in range(4))
    pair = "".join(rng.choice(_LETTERS) for _ in range(2))
    return f"SN {block}-{pair}-{rng.randint(10, 99)}"


def _price(rng: random.Random) -> str:
    """A price tag. ASCII ``$`` only — see :func:`canvas.draw_text`."""
    return f"${rng.randint(2, 899)}.{rng.choice(('00', '49', '95', '99'))}"


def _sign(rng: random.Random) -> str:
    return rng.choice(_SIGN_WORDS)


_KINDS = (
    ("plate", _plate),
    ("serial", _serial),
    ("price", _price),
    ("sign", _sign),
)


def build(rng: random.Random, index: int) -> GeneratedSample:
    kind, make = _KINDS[index % len(_KINDS)]
    text = make(rng)
    difficulty = canvas.difficulty_for(index)

    background = canvas.paper(WIDTH, HEIGHT, rng, tint=232)
    draw = ImageDraw.Draw(background)

    # A label plate rather than text floating on a page: the border gives the
    # model an edge to find, which is what a real sign or sticker provides.
    margin_x, margin_y = 70, 96
    plate_box = (margin_x, margin_y, WIDTH - margin_x, HEIGHT - margin_y)
    plate_fill = (250, 250, 248) if kind != "sign" else (30, 46, 84)
    ink: canvas.RGB = canvas.INK[index % len(canvas.INK)] if kind != "sign" else (240, 242, 246)

    draw.rounded_rectangle(plate_box, radius=14, fill=plate_fill, outline=(120, 122, 130), width=3)

    size = 54 if len(text) <= 12 else 42
    while canvas.text_width(draw, text, size, bold=True) > (plate_box[2] - plate_box[0]) - 40:
        size -= 2

    canvas.draw_text(
        draw,
        ((plate_box[0] + plate_box[2]) / 2, (plate_box[1] + plate_box[3]) / 2),
        text,
        size,
        ink,
        bold=True,
        anchor="mm",
    )

    image = background
    if difficulty in ("medium", "hard"):
        image = canvas.speckle(image, rng, amount=44 if difficulty == "hard" else 22)
    if difficulty == "hard":
        image = canvas.rotate(image, rng.uniform(-3.5, 3.5), (228, 228, 226))
        # Uneven exposure across the frame, the way a phone photo of a label is
        # brighter on one side. Applied last so it also dims the plate border.
        image = Image.blend(image, _vignette(image, rng), alpha=0.35)

    return GeneratedSample(
        sample_id=f"ocr-{index:04d}",
        task_type=TaskType.OCR_TEXT,
        prompt=PROMPT,
        image=image,
        ground_truth=text,
        tags=[kind],
        difficulty=difficulty,
    )


def _vignette(image: Image.Image, rng: random.Random) -> Image.Image:
    """A soft brightness gradient from one randomly chosen edge."""
    width, height = image.size
    gradient = Image.linear_gradient("L").resize((width, height), Image.Resampling.BILINEAR)
    gradient = gradient.rotate(rng.choice((0, 90, 180, 270)))
    shaded = gradient.point(lambda value: 150 + value // 3)
    return Image.composite(image, Image.new("RGB", image.size, (40, 40, 44)), shaded)


SPEC = DatasetSpec(
    slug="ocr-mini",
    version="1.0.0",
    name="OCR Mini",
    description=(
        "Short strings on plates, labels, price tags and signs. Built from "
        "confusable characters (0/O, 1/I, 5/S, 8/B) so a transcription has to be "
        "read rather than guessed. A third of the samples add grain, rotation and "
        "uneven exposure."
    ),
    task_type=TaskType.OCR_TEXT,
    sample_count=120,
    seed=20260804,
    build=build,
)
