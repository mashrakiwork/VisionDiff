"""``invoice-extract-mini`` — pull structured fields out of a rendered invoice.

The closest thing here to real industrial document work, and the Dataset with the
most interesting failure modes: a Model can read every character on the page and
still return the wrong ``total`` because it picked up the subtotal, or return a
date in the format it saw rather than the format it was asked for. Field-level F1
scores those partial successes honestly instead of marking the whole extraction
wrong.

Two deliberate sources of difficulty:

* **The date is displayed in one of two unambiguous formats but always requested
  as ISO**, so the Model has to convert rather than copy. ``03/12/2026`` is
  excluded on purpose — it means two different days on two continents, and a
  Sample whose Ground Truth depends on the reader's nationality is a broken
  Sample.
* **The tax rate is never zero**, so the total and the subtotal are always
  different numbers sitting two lines apart. A Model that grabs the wrong one is
  visibly wrong, which it would not be if the two ever coincided.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from PIL import ImageDraw

from app.core.glossary import TaskType
from app.datasets.builtin import canvas
from app.datasets.builtin.spec import DatasetSpec, GeneratedSample

#: Tall enough for the seven-line variant with its totals block, and no taller —
#: half a page of blank paper is wasted resolution in an image the Model pays
#: tokens to look at.
WIDTH, HEIGHT = 760, 750

#: The keys the Model is asked for. The prompt lists them verbatim, and the
#: Scorer compares field by field, so this tuple is the contract.
FIELDS = ("invoice_number", "invoice_date", "vendor_name", "currency", "total")

PROMPT = (
    "Extract the following fields from this invoice and reply with a single JSON "
    "object and nothing else: "
    "invoice_number (as printed), invoice_date (in YYYY-MM-DD format), "
    "vendor_name (the company issuing the invoice), currency (the three-letter "
    "ISO code), total (the final amount due, digits and a decimal point only)."
)

_PREFIXES = ("North", "Bell", "Harrow", "Ashby", "Calder", "Merrow", "Stanton", "Wexford")
_STEMS = ("wind", "haven", "gate", "field", "brook", "ridge", "moor", "cross")
_TRADES = ("Optics", "Logistics", "Fabrication", "Instruments", "Packaging", "Components")
_SUFFIXES = ("Ltd", "GmbH", "B.V.", "S.p.A.", "Inc")

#: Amounts are printed with the ISO code rather than a symbol. Aileron has no
#: ``€`` or ``£`` glyph, and an invoice whose currency renders as an empty box
#: cannot be extracted from.
_CURRENCIES = ("USD", "EUR", "GBP", "CHF")

#: Month names spelled out rather than taken from ``strftime("%b")``, which is
#: locale-dependent — the same seed would otherwise produce "Mar" on one machine
#: and "mars" on another, and the Datasets would stop being reproducible.
_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_ITEMS = (
    "Aluminium bracket",
    "Sensor housing",
    "Cable assembly",
    "Gasket set",
    "Calibration service",
    "Optical filter",
    "Mounting rail",
    "Freight and handling",
    "Extended warranty",
    "Machined spacer",
)

_EPOCH = date(2025, 1, 1)


def _vendor(rng: random.Random) -> str:
    return (
        f"{rng.choice(_PREFIXES)}{rng.choice(_STEMS)} {rng.choice(_TRADES)} {rng.choice(_SUFFIXES)}"
    )


def _invoice_number(rng: random.Random) -> str:
    style = rng.randrange(3)
    if style == 0:
        return f"INV-{rng.randint(2025, 2026)}-{rng.randint(1000, 9999)}"
    if style == 1:
        return f"{rng.choice('ABCDEFGHJK')}{rng.randint(10000, 99999)}"
    return f"{rng.randint(100, 999)}-{rng.randint(100000, 999999)}"


def _money(value: float) -> str:
    """Digits and a decimal point only — the form the prompt asks for."""
    return f"{value:.2f}"


def _grouped(value: float) -> str:
    """The form printed on the page, with thousands separators."""
    return f"{value:,.2f}"


def build(rng: random.Random, index: int) -> GeneratedSample:
    difficulty = canvas.difficulty_for(index)
    vendor = _vendor(rng)
    number = _invoice_number(rng)
    issued = _EPOCH + timedelta(days=rng.randint(0, 640))
    code = rng.choice(_CURRENCIES)

    line_count = {"easy": 3, "medium": 5, "hard": 7}[difficulty]
    lines = [
        (
            rng.choice(_ITEMS),
            rng.randint(1, 24),
            round(rng.uniform(4.5, 480.0), 2),
        )
        for _ in range(line_count)
    ]
    subtotal = round(sum(quantity * price for _, quantity, price in lines), 2)
    # Never zero: a zero-rated invoice would print the same number for subtotal
    # and total, and a Model that confused the two would score as correct.
    tax_rate = rng.choice((0.05, 0.09, 0.17, 0.20))
    tax = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax, 2)

    image = canvas.paper(WIDTH, HEIGHT, rng, tint=250)
    draw = ImageDraw.Draw(image)
    ink = canvas.INK[0]
    muted = (108, 112, 122)

    left, right = 56, WIDTH - 56
    y = 58.0

    canvas.draw_text(draw, (left, y), vendor, 26, ink, bold=True)
    canvas.draw_text(draw, (right, y + 4), "INVOICE", 30, (150, 154, 164), bold=True, anchor="ra")
    y += 36
    canvas.draw_text(draw, (left, y), f"{rng.randint(1, 240)} Kingsway Road", 14, muted)
    y += 20
    canvas.draw_text(draw, (left, y), f"Unit {rng.randint(1, 40)}, Industrial Estate", 14, muted)

    y += 52
    draw.line((left, y, right, y), fill=(206, 208, 216), width=2)
    y += 22

    # Displayed date format varies; the prompt always asks for ISO, so this is a
    # conversion task rather than a copy task.
    shown_date = (
        issued.isoformat()
        if rng.random() < 0.5
        else f"{issued.day} {_MONTHS[issued.month - 1]} {issued.year}"
    )
    for label, value in (
        ("Invoice number", number),
        ("Invoice date", shown_date),
        ("Payment terms", f"Net {rng.choice((14, 30, 45, 60))} days"),
    ):
        canvas.draw_text(draw, (left, y), label, 14, muted)
        canvas.draw_text(draw, (left + 150, y), value, 15, ink, bold=True)
        y += 26

    y += 26
    canvas.draw_text(draw, (left, y), "Description", 14, muted)
    canvas.draw_text(draw, (left + 330, y), "Qty", 14, muted, anchor="ra")
    canvas.draw_text(draw, (left + 470, y), "Unit price", 14, muted, anchor="ra")
    canvas.draw_text(draw, (right, y), "Amount", 14, muted, anchor="ra")
    y += 20
    draw.line((left, y, right, y), fill=(206, 208, 216), width=1)
    y += 14

    for description, quantity, price in lines:
        canvas.draw_text(draw, (left, y), description, 15, ink)
        canvas.draw_text(draw, (left + 330, y), str(quantity), 15, ink, anchor="ra")
        canvas.draw_text(draw, (left + 470, y), _grouped(price), 15, ink, anchor="ra")
        canvas.draw_text(draw, (right, y), _grouped(quantity * price), 15, ink, anchor="ra")
        y += 28

    y += 10
    draw.line((left + 360, y, right, y), fill=(206, 208, 216), width=1)
    y += 16

    for label, amount, bold in (
        ("Subtotal", subtotal, False),
        (f"Tax ({tax_rate * 100:.0f}%)", tax, False),
        ("Total due", total, True),
    ):
        canvas.draw_text(draw, (left + 400, y), label, 15, ink if bold else muted, bold=bold)
        canvas.draw_text(
            draw,
            (right, y),
            f"{code} {_grouped(amount)}",
            17 if bold else 15,
            ink,
            bold=bold,
            anchor="ra",
        )
        y += 30

    y += 24
    canvas.draw_text(draw, (left, y), f"Please quote {number} with payment.", 13, muted)

    if difficulty in ("medium", "hard"):
        image = canvas.speckle(image, rng, amount=16 if difficulty == "medium" else 30)
    if difficulty == "hard":
        image = canvas.rotate(image, rng.uniform(-1.6, 1.6), (248, 248, 246))

    return GeneratedSample(
        sample_id=f"invoice-{index:04d}",
        task_type=TaskType.JSON_EXTRACT,
        prompt=PROMPT,
        image=image,
        ground_truth={
            "invoice_number": number,
            "invoice_date": issued.isoformat(),
            "vendor_name": vendor,
            "currency": code,
            "total": _money(total),
        },
        tags=[f"lines:{line_count}", f"currency:{code}"],
        difficulty=difficulty,
    )


SPEC = DatasetSpec(
    slug="invoice-extract-mini",
    version="1.0.0",
    name="Invoice Extract Mini",
    description=(
        "Rendered invoices with five fields to extract as JSON. The date is shown "
        "in a different format from the one requested, so it has to be converted "
        "rather than copied, and tax is never zero, so the total and the subtotal "
        "are always distinguishable."
    ),
    task_type=TaskType.JSON_EXTRACT,
    sample_count=100,
    seed=20260807,
    build=build,
)
