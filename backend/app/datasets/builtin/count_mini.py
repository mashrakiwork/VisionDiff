"""``count-mini`` — count instances of one shape and colour among distractors.

Counting is where vision-language models fail in a way that is easy to see and
hard to argue with: the answer is a single integer, either right or wrong, with
no partial credit and no annotation dispute. It is also the task where an
off-by-one is diagnostic rather than random, which is why the Scorer reports
near-misses separately.

Every scene contains distractors that share either the colour or the shape of
the target, never both. A scene where the target is the only thing present would
be answerable without counting.
"""

from __future__ import annotations

import random

from PIL import ImageDraw

from app.core.glossary import TaskType
from app.datasets.builtin import canvas
from app.datasets.builtin.spec import DatasetSpec, GeneratedSample

SIZE = 512

#: Counts stay in single digits by design. Beyond about ten, humans stop counting
#: and start estimating too, so a miss would no longer be evidence about a Model.
MIN_COUNT, MAX_COUNT = 1, 9

_SHAPES = ("circle", "square", "triangle")
_PLURAL = {"circle": "circles", "square": "squares", "triangle": "triangles"}

#: Rejection sampling gives up eventually rather than looping forever on a scene
#: that will not fit; the caller then draws a smaller radius instead.
_PLACEMENT_ATTEMPTS = 400


def _place(
    rng: random.Random, existing: list[tuple[float, float, float]], radius: float
) -> tuple[float, float] | None:
    """Find a centre that does not touch anything already placed.

    Overlapping shapes would make the true count ambiguous, and Ground Truth that
    a careful human could dispute is worthless.
    """
    margin = radius + 14
    for _ in range(_PLACEMENT_ATTEMPTS):
        x = rng.uniform(margin, SIZE - margin)
        y = rng.uniform(margin, SIZE - margin)
        if all(
            (x - ox) ** 2 + (y - oy) ** 2 > (radius + oradius + 12) ** 2
            for ox, oy, oradius in existing
        ):
            return x, y
    return None


def _draw_shape(
    draw: ImageDraw.ImageDraw, shape: str, x: float, y: float, radius: float, color: canvas.RGB
) -> None:
    if shape == "circle":
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    elif shape == "square":
        side = radius * 0.9
        draw.rectangle((x - side, y - side, x + side, y + side), fill=color)
    else:
        draw.polygon(
            [
                (x, y - radius),
                (x - radius * 0.92, y + radius * 0.8),
                (x + radius * 0.92, y + radius * 0.8),
            ],
            fill=color,
        )


def build(rng: random.Random, index: int) -> GeneratedSample:
    difficulty = canvas.difficulty_for(index)
    target_shape = rng.choice(_SHAPES)
    color_names = list(canvas.COUNT_COLORS)
    target_color = rng.choice(color_names)

    count = rng.randint(MIN_COUNT, MAX_COUNT)
    # Harder scenes are busier: more distractors means the target cannot be found
    # by "everything that stands out".
    distractors = {
        "easy": rng.randint(2, 5),
        "medium": rng.randint(6, 11),
        "hard": rng.randint(12, 20),
    }[difficulty]

    image = canvas.paper(SIZE, SIZE, rng, tint=242)
    draw = ImageDraw.Draw(image)

    placed: list[tuple[float, float, float]] = []
    radius = {"easy": 34.0, "medium": 27.0, "hard": 22.0}[difficulty]

    for _ in range(count):
        spot = _place(rng, placed, radius)
        if spot is None:
            break
        placed.append((spot[0], spot[1], radius))
        _draw_shape(draw, target_shape, spot[0], spot[1], radius, canvas.COUNT_COLORS[target_color])

    # The scene may be too crowded to fit every target. Ground Truth is what was
    # actually drawn, never what was intended.
    actual_count = len(placed)

    other_shapes = [s for s in _SHAPES if s != target_shape]
    other_colors = [c for c in color_names if c != target_color]
    for _ in range(distractors):
        spot = _place(rng, placed, radius)
        if spot is None:
            break
        placed.append((spot[0], spot[1], radius))
        # Share the colour or the shape, never both — a distractor that matches
        # on both would be a target.
        if rng.random() < 0.5:
            shape, color = rng.choice(other_shapes), target_color
        else:
            shape, color = target_shape, rng.choice(other_colors)
        _draw_shape(draw, shape, spot[0], spot[1], radius, canvas.COUNT_COLORS[color])

    if difficulty == "hard":
        image = canvas.speckle(image, rng, amount=18)

    prompt = (
        f"How many {target_color} {_PLURAL[target_shape]} are in this image? "
        "Reply with a single number and nothing else."
    )

    return GeneratedSample(
        sample_id=f"count-{index:04d}",
        task_type=TaskType.COUNTING,
        prompt=prompt,
        image=image,
        ground_truth=actual_count,
        tags=[target_shape, target_color],
        difficulty=difficulty,
    )


SPEC = DatasetSpec(
    slug="count-mini",
    version="1.0.0",
    name="Count Mini",
    description=(
        "Count the shapes of one colour among distractors that share either the "
        "colour or the shape, never both. Shapes never overlap, so the answer is "
        "exact rather than a matter of interpretation."
    ),
    task_type=TaskType.COUNTING,
    sample_count=120,
    seed=20260805,
    build=build,
)
