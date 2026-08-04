"""Getting the answer out of whatever the Model actually said.

Every bundled prompt ends with an instruction like *"reply with a single number
and nothing else"*. Models comply to varying degrees, and something has to turn
``"There are 4 red circles in the image."`` into ``4``.

That something is a fairness mechanism, so it is built to two rules:

**Narrow.** Each helper recognises a small, fixed set of shapes. It does not grow
a special case every time a Model phrases something new, because the list of
phrasings is unbounded and whichever ones we happened to think of would advantage
the Models that use them. Where a heuristic would have to guess, the helper
returns ``None`` and the Scorer records a parse failure — which is visible in the
Report, unlike a wrong guess.

**Symmetric.** The Baseline and the Candidate are parsed by the same code at the
same version, and the version is part of the Run Fingerprint. Changing a rule
here invalidates cached Runs rather than quietly shifting the comparison.

The one concession to prose is :func:`strip_answer_label`, which removes a
leading ``"the answer is"``-style label. It is a single documented regex applied
to both sides, not a per-Model allowance.
"""

from __future__ import annotations

import json
import re
from typing import Any

#: Numbers as they appear in model output: an optional sign, optional thousands
#: separators, optional decimal part. ``1,234.50`` and ``-3`` both match; the
#: grouped alternative comes first so ``1,234`` is not read as ``1``.
_NUMBER_PATTERN = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d+(?:\.\d+)?")

#: The same, minus the thousands-separator alternative. Used where commas
#: separate values rather than group digits: ``100,200,500,600`` is four
#: coordinates, and reading the first two as ``100200`` loses the box entirely.
_PLAIN_NUMBER_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?")

#: Spelled-out counts. Only up to twenty, and only because counting prompts are
#: the one place a Model routinely answers in words ("There are three circles").
#: Beyond twenty it stops happening, and a longer table would be dead code.
_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "none": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

#: ```json … ``` and friends. Models fence structured output even when told not to.
_FENCE_PATTERN = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n?(?P<body>.*?)\n?\s*```\s*$", re.DOTALL)

#: A leading label before the answer proper. Deliberately a closed set of four
#: nouns and two connectives — see the module docstring.
_LABEL_PATTERN = re.compile(
    r"^\s*(?:the\s+)?(?:answer|value|result|category|count|total)\s*(?:is|:|=)\s*",
    re.IGNORECASE,
)

#: ``A``, ``A.``, ``(B)``, ``c)`` at the very start of a reply.
#:
#: A letter followed by a *space* is deliberately not a match. "a purple
#: aeroplane" begins with a letter and a space, and reading that as option A
#: would turn a Model that answered off-list into a Model that picked the first
#: option — inventing an answer, which is the one thing extraction must never do.
#: So the letter must either end the reply or be followed by an enumeration mark.
_CHOICE_LETTER_PATTERN = re.compile(r"^\(?([A-Za-z])(?:[).:]|$)")

#: Some Models emit boxes on a 0-1000 grid rather than 0-1. Rescaled rather than
#: rejected, because it is a documented convention of several vision Models
#: rather than a guess about one Model's habits.
_BBOX_GRID = 1000.0


def strip_code_fences(text: str) -> str:
    """Unwrap a fenced block, leaving anything unfenced untouched."""
    match = _FENCE_PATTERN.match(text)
    return match.group("body") if match else text


def strip_answer_label(text: str) -> str:
    """Remove a leading ``"the answer is"``-style label. Applied to both sides."""
    return _LABEL_PATTERN.sub("", text, count=1)


def clean_answer_text(text: str) -> str:
    """Fences off, label off, surrounding quotes off, whitespace trimmed.

    The shared first step of every text-comparing Scorer. Formatting is removed;
    prose is not — a Model that wrapped its answer in a sentence is answering the
    question it was asked less well than one that did not, and that is a real
    difference between them rather than a parsing problem to paper over.
    """
    cleaned = strip_answer_label(strip_code_fences(text).strip()).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"'`":
        cleaned = cleaned[1:-1].strip()
    return cleaned


def extract_number(text: str) -> float | None:
    """The Model's numeric answer, or ``None`` if it did not give one.

    Takes the **last** number in the reply. Models that reason before answering
    restate the question's figures first and conclude with the answer — *"the
    March bar is 40 and February is 25, so the difference is 15"* — so the last
    number is the answer far more often than the first is.
    """
    cleaned = clean_answer_text(text)

    if matches := _NUMBER_PATTERN.findall(cleaned):
        try:
            return float(matches[-1].replace(",", "").lstrip("+"))
        except ValueError:  # pragma: no cover - the pattern guarantees a float.
            return None

    words = [word.strip(".,;:!?").lower() for word in cleaned.split()]
    for word in reversed(words):
        if word in _NUMBER_WORDS:
            return float(_NUMBER_WORDS[word])
    return None


def extract_integer(text: str) -> int | None:
    """A whole-number answer. ``"4.0"`` counts; ``"4.5"`` does not.

    A count is an integer, and a Model that answered 4.5 did not miscount — it
    answered something that is not a count at all. Rounding it would invent a
    reading the Model never gave.
    """
    value = extract_number(text)
    if value is None or value != int(value):
        return None
    return int(value)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """The first complete JSON object in the reply.

    Scanned with a brace counter that respects strings and escapes, rather than a
    regex: a value containing ``}`` — an address, a price with a currency format
    — would truncate a regex match and turn a correct extraction into a parse
    failure.
    """
    candidate = strip_code_fences(text).strip()

    start = candidate.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(candidate)):
        char = candidate[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return _load_object(candidate[start : index + 1])

    return None


def _load_object(payload: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_choice(text: str, choices: list[str]) -> str | None:
    """Which option the Model picked, as the option's own text.

    Four shapes, in decreasing confidence: the option verbatim, a leading choice
    letter, an option appearing exactly once anywhere in the reply, and otherwise
    nothing. The third is what handles *"The answer is B) a red car."*; the
    "exactly once" requirement is what stops *"not A, but B"* from resolving to
    whichever option the scan happened to meet first.
    """
    from app.scoring.text import normalize_text

    if not choices:
        return None

    cleaned = clean_answer_text(text)
    normalized = normalize_text(cleaned)
    normalized_choices = [normalize_text(choice) for choice in choices]

    for choice, candidate in zip(choices, normalized_choices, strict=True):
        if candidate and normalized == candidate:
            return choice

    if match := _CHOICE_LETTER_PATTERN.match(cleaned):
        index = ord(match.group(1).upper()) - ord("A")
        if 0 <= index < len(choices):
            return choices[index]

    padded = f" {normalized} "
    found = [
        choice
        for choice, candidate in zip(choices, normalized_choices, strict=True)
        if candidate and padded.count(f" {candidate} ") == 1
    ]
    return found[0] if len(found) == 1 else None


def extract_bbox(text: str) -> list[float] | None:
    """A bounding box as ``[x0, y0, x1, y1]``, normalised to 0-1.

    Accepts a 0-1 box directly and rescales a 0-1000 one. Anything else — pixel
    coordinates, whose scale cannot be recovered without the image dimensions the
    Scorer deliberately cannot see — is a parse failure.
    """
    numbers = [float(match) for match in _PLAIN_NUMBER_PATTERN.findall(text)]
    if len(numbers) < 4:
        return None

    box = numbers[:4]
    if all(0.0 <= value <= 1.0 for value in box):
        return box
    if all(0.0 <= value <= _BBOX_GRID for value in box):
        return [value / _BBOX_GRID for value in box]
    return None
