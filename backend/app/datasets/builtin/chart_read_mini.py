"""``chart-read-mini`` — read a value off a bar chart.

Chart questions are where a model has to combine three separate abilities: find
the labelled bar, follow it to the axis, and do arithmetic on what it read.
Models routinely manage the first two and fail the third, and a Comparison shows
that split directly because the question types are tagged.

Values are chosen so that every question has exactly one defensible answer: the
maximum is always unique, and difference questions never come out negative.
"""

from __future__ import annotations

import random

from PIL import ImageDraw

from app.core.glossary import TaskType
from app.datasets.builtin import canvas
from app.datasets.builtin.spec import DatasetSpec, GeneratedSample

WIDTH, HEIGHT = 700, 460
PLOT = (96, 70, WIDTH - 40, HEIGHT - 74)

_CATEGORIES = (
    "Alpha",
    "Bravo",
    "Delta",
    "Echo",
    "Foxtrot",
    "Golf",
    "Hotel",
    "India",
    "Juliet",
    "Kilo",
)

_TITLES = (
    "Units shipped by region",
    "Support tickets by team",
    "Downloads by channel",
    "Defects by line",
    "Orders by warehouse",
    "Signups by campaign",
)

_BAR_COLORS: tuple[canvas.RGB, ...] = (
    (58, 108, 196),
    (46, 140, 118),
    (168, 96, 44),
    (120, 82, 176),
)


def _values(rng: random.Random, count: int) -> list[int]:
    """Distinct values with a unique maximum, on a round scale.

    Ties would make "which is highest" unanswerable, and a Sample whose Ground
    Truth is arguable is worse than no Sample at all.
    """
    step = rng.choice((5, 10, 25))
    pool = list(range(step, step * 21, step))
    rng.shuffle(pool)
    return pool[:count]


def build(rng: random.Random, index: int) -> GeneratedSample:
    difficulty = canvas.difficulty_for(index)
    count = {"easy": rng.randint(4, 5), "medium": rng.randint(5, 7), "hard": rng.randint(7, 9)}[
        difficulty
    ]

    categories = rng.sample(_CATEGORIES, count)
    values = _values(rng, count)
    title = rng.choice(_TITLES)
    bar_color = _BAR_COLORS[index % len(_BAR_COLORS)]

    image = canvas.paper(WIDTH, HEIGHT, rng, tint=250)
    draw = ImageDraw.Draw(image)
    ink = canvas.INK[0]

    top = max(values)
    # Round the axis up to a tick so the tallest bar never touches the frame.
    tick = max(5, _nice_tick(top))
    axis_max = ((top + tick - 1) // tick) * tick

    canvas.draw_text(draw, (PLOT[0] - 40, 30), title, 21, ink, bold=True)

    # Gridlines and y-axis labels first, so bars sit on top of them.
    for value in range(0, axis_max + 1, tick):
        y = PLOT[3] - (value / axis_max) * (PLOT[3] - PLOT[1])
        draw.line((PLOT[0], y, PLOT[2], y), fill=(212, 214, 220), width=1)
        canvas.draw_text(draw, (PLOT[0] - 12, y), str(value), 15, (92, 96, 106), anchor="rm")

    draw.line((PLOT[0], PLOT[1], PLOT[0], PLOT[3]), fill=ink, width=2)
    draw.line((PLOT[0], PLOT[3], PLOT[2], PLOT[3]), fill=ink, width=2)

    slot = (PLOT[2] - PLOT[0]) / count
    bar_width = slot * 0.58
    for position, (label, value) in enumerate(zip(categories, values, strict=True)):
        centre = PLOT[0] + slot * (position + 0.5)
        height = (value / axis_max) * (PLOT[3] - PLOT[1])
        draw.rectangle(
            (centre - bar_width / 2, PLOT[3] - height, centre + bar_width / 2, PLOT[3]),
            fill=bar_color,
        )
        canvas.draw_text(draw, (centre, PLOT[3] + 10), label, 15, ink, anchor="ma")

    # Only the easy band prints the value above each bar. Without labels the value
    # has to be read off the axis, which is the actual skill being measured.
    if difficulty == "easy":
        for position, value in enumerate(values):
            centre = PLOT[0] + slot * (position + 0.5)
            height = (value / axis_max) * (PLOT[3] - PLOT[1])
            canvas.draw_text(draw, (centre, PLOT[3] - height - 8), str(value), 14, ink, anchor="md")

    question, answer, kind = _question(rng, categories, values)

    return GeneratedSample(
        sample_id=f"chart-{index:04d}",
        task_type=TaskType.CHART_QA,
        prompt=question,
        image=image,
        ground_truth=answer,
        tags=[kind],
        difficulty=difficulty,
    )


def _nice_tick(top: int) -> int:
    for candidate in (5, 10, 20, 25, 50, 100):
        if top / candidate <= 8:
            return candidate
    return 200


def _question(
    rng: random.Random, categories: list[str], values: list[int]
) -> tuple[str, int | str, str]:
    """Pick a question, its exact answer, and a tag naming its kind."""
    pairs = dict(zip(categories, values, strict=True))
    kind = rng.choice(("lookup", "argmax", "difference", "threshold"))

    if kind == "lookup":
        label = rng.choice(categories)
        return (
            (
                f"What is the value of {label} in this chart? "
                "Reply with a single number and nothing else."
            ),
            pairs[label],
            kind,
        )

    if kind == "argmax":
        top = max(pairs, key=lambda name: pairs[name])
        return (
            (
                "Which category has the highest value in this chart? "
                "Reply with the category name only."
            ),
            top,
            kind,
        )

    if kind == "difference":
        first, second = rng.sample(categories, 2)
        high, low = sorted((first, second), key=lambda name: -pairs[name])
        return (
            (
                f"How much larger is {high} than {low} in this chart? "
                "Reply with a single number and nothing else."
            ),
            pairs[high] - pairs[low],
            kind,
        )

    threshold = sorted(values)[len(values) // 2]
    return (
        (
            f"How many categories have a value greater than {threshold}? "
            "Reply with a single number and nothing else."
        ),
        sum(1 for value in values if value > threshold),
        kind,
    )


SPEC = DatasetSpec(
    slug="chart-read-mini",
    version="1.0.0",
    name="Chart Read Mini",
    description=(
        "Bar charts with four question kinds: read one value, name the largest, "
        "subtract two bars, or count bars above a threshold. Two thirds of the "
        "charts omit value labels, so the number has to come off the axis."
    ),
    task_type=TaskType.CHART_QA,
    sample_count=120,
    seed=20260806,
    build=build,
)
