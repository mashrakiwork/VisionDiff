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

from PIL import Image, ImageDraw, ImageFilter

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


_STREETS = ("MILL", "ASHGROVE", "KESTREL", "HARBOUR", "LINDEN", "QUARRY", "BRIDGE", "FENWICK")
_SUFFIXES = ("ROAD", "LANE", "WAY", "STREET", "CLOSE")
_TOWNS = ("NORTHWOOD", "CALDERTON", "EASTMARSH", "HOLLOWFIELD", "WESTBRIDGE")


def _address(rng: random.Random) -> str:
    """A three-line delivery label — the longest thing here, by design.

    Multi-line is what a short-string dataset was missing most: a model can
    transcribe eight confusable characters and still lose a line break, drop a
    unit number, or reorder a postcode. The Scorer collapses whitespace, so the
    line breaks themselves are not the test — the *content* of every line being
    present and in order is.
    """
    unit = rng.randint(1, 240)
    street = f"{rng.choice(_STREETS)} {rng.choice(_SUFFIXES)}"
    postcode = (
        f"{rng.choice(_LETTERS)}{rng.choice(_LETTERS)}{rng.randint(1, 29)} "
        f"{rng.randint(1, 9)}{rng.choice(_LETTERS)}{rng.choice(_LETTERS)}"
    )
    return f"UNIT {unit} {street}\n{rng.choice(_TOWNS)}\n{postcode}"


def _batch(rng: random.Random) -> str:
    """A two-line batch stamp: a long alphanumeric run plus a date and quantity.

    Sixteen unbroken confusable characters, which is where a quantised encoder
    starts substituting rather than reading — and long enough that a model with a
    weak vision tower drops or duplicates a character somewhere in the middle
    while getting both ends right.
    """
    body = "".join(rng.choice(_LETTERS + _DIGITS) for _ in range(16))
    return (
        f"BATCH {body}\n"
        f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/202{rng.randint(4, 9)} "
        f"QTY {rng.randint(100, 9999)}"
    )


_KINDS = (
    ("plate", _plate),
    ("serial", _serial),
    ("price", _price),
    ("sign", _sign),
    ("address", _address),
    ("batch", _batch),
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

    lines = text.split("\n")
    longest = max(lines, key=len)

    # Sized to the longest line, then shrunk until it fits. Multi-line labels
    # therefore render small and dense, which is the point: reading eight large
    # characters and reading three cramped lines are different tasks, and the
    # first was the only one this dataset used to ask.
    size = 54 if len(longest) <= 12 else 40 if len(lines) == 1 else 30
    available = (plate_box[2] - plate_box[0]) - 40
    while size > 12 and canvas.text_width(draw, longest, size, bold=True) > available:
        size -= 2

    line_height = size + 8
    centre_y = (plate_box[1] + plate_box[3]) / 2 - (len(lines) - 1) * line_height / 2
    for offset, line in enumerate(lines):
        canvas.draw_text(
            draw,
            ((plate_box[0] + plate_box[2]) / 2, centre_y + offset * line_height),
            line,
            size,
            ink,
            bold=True,
            anchor="mm",
        )

    image = background
    # Harder than it was at every band. The previous settings left the whole
    # dataset readable — Qwen3-VL-2B scored 1.000, 120 of 120, hard band
    # included — so it could not separate two competent models, which is the one
    # thing a comparison dataset has to do.
    if difficulty in ("medium", "hard"):
        image = canvas.speckle(image, rng, amount=70 if difficulty == "hard" else 38)
    if difficulty == "hard":
        image = canvas.rotate(image, rng.uniform(-6.5, 6.5), (228, 228, 226))
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.6, 1.1)))
        # Uneven exposure across the frame, the way a phone photo of a label is
        # brighter on one side. Applied last so it also dims the plate border.
        image = Image.blend(image, _vignette(image, rng), alpha=0.5)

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
    """A soft brightness gradient from one randomly chosen edge.

    Built square and then centre-cropped. Rotating a 640x360 gradient by 90
    keeps the canvas and leaves the corners unfilled, which composites as a hard
    rectangular seam across the frame — visible but subtle at the old strength,
    and unmissable once the shading was deepened. Degradation is supposed to look
    like a bad photograph, not like a bug.
    """
    width, height = image.size
    side = max(width, height)
    gradient = Image.linear_gradient("L").resize((side, side), Image.Resampling.BILINEAR)
    gradient = gradient.rotate(rng.choice((0, 90, 180, 270)))
    left, top = (side - width) // 2, (side - height) // 2
    gradient = gradient.crop((left, top, left + width, top + height))

    shaded = gradient.point(lambda value: 150 + value // 3)
    return Image.composite(image, Image.new("RGB", image.size, (40, 40, 44)), shaded)


SPEC = DatasetSpec(
    slug="ocr-mini",
    # 2.0.0 is a widening, not a fix. 1.0.0 saturated — Qwen3-VL-2B scored 1.000,
    # 120 of 120, hard band included — so it could not tell two competent models
    # apart, which is the one thing a comparison dataset has to do. The version
    # moves because the content hash moves: runs recorded against 1.0.0 measured a
    # different dataset and keep saying so.
    version="2.0.0",
    name="OCR Mini",
    description=(
        "Plates, serials, price tags, signs, three-line delivery labels and "
        "two-line batch stamps. Built from confusable characters (0/O, 1/I, 5/S, "
        "8/B) so a transcription has to be read rather than guessed. Multi-line "
        "labels and sixteen-character unbroken runs render small and dense; a "
        "third of the samples add grain, rotation, blur and uneven exposure."
    ),
    task_type=TaskType.OCR_TEXT,
    sample_count=120,
    seed=20260804,
    build=build,
)
