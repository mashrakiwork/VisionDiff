"""Text normalisation and string metrics shared by the Scorers.

One normalisation, used everywhere. If two Scorers disagreed about whether
trailing punctuation matters, two Datasets of the same Task Type would not be
comparable, and the difference would be invisible in the Report.

The rules, in order:

1. **Unicode NFKC**, then an explicit quote and dash fold. NFKC turns a
   full-width digit into an ASCII one but leaves curly quotes and en dashes
   exactly as they are, so the second step is not redundant: without it a
   possessive typed with U+2019 and one typed with an ASCII apostrophe are
   different answers.
2. **Casefold.** No Ground Truth in VisionDiff is case-sensitive.
3. **Edge punctuation only.** Punctuation and symbols are stripped from the ends
   of each whitespace-separated token, never from inside it. This is the whole
   trick: ``"£12.50"`` becomes ``12.50`` rather than ``1250``, so a price that
   was misread as twelve hundred and fifty is still wrong, while a trailing
   full stop or a wrapping quote is still ignored.
4. **Whitespace collapse.**
"""

from __future__ import annotations

import unicodedata
from collections import Counter

#: Dropped by :func:`normalize_text` when ``strip_articles`` is set. Only the
#: English articles: this is the VQA convention, and VisionDiff's prompts and
#: Ground Truth are English throughout.
_ARTICLES = frozenset({"a", "an", "the"})

#: Levenshtein is quadratic, and a Model that ignores "reply with the text only"
#: can return a paragraph. Sample answers are short by construction — the longest
#: bundled Ground Truth is a two-line address — so anything past this is already
#: wrong by a wide margin and the exact distance carries no information.
_MAX_DISTANCE_CHARS = 2048

#: Typographic punctuation that NFKC does **not** fold, mapped to its ASCII
#: equivalent. Curly quotes are the case that matters: they appear *inside* a
#: token, where edge stripping never sees them, so a Model whose tokenizer emits
#: them would be marked wrong on every possessive it transcribed correctly.
#:
#: Written as codepoints rather than literals. These characters are by definition
#: hard to tell apart from their ASCII counterparts on screen — which is the
#: reason the table exists — and a reader checking it needs the codepoint, not a
#: glyph they cannot distinguish from the one beside it.
_PUNCTUATION_FOLD = str.maketrans(
    {
        # Single quotation marks: the curly pair, low-9 and high-reversed-9.
        **dict.fromkeys(map(chr, (0x2018, 0x2019, 0x201A, 0x201B)), "'"),
        # Double quotation marks, the same four shapes.
        **dict.fromkeys(map(chr, (0x201C, 0x201D, 0x201E, 0x201F)), '"'),
        # Hyphen, non-breaking hyphen, figure dash, en dash, em dash,
        # horizontal bar.
        **dict.fromkeys(map(chr, range(0x2010, 0x2016)), "-"),
    }
)


def _is_edge_punctuation(char: str) -> bool:
    """Punctuation or a symbol: the classes safe to shave off a token's ends.

    Symbols are included so a currency sign or a stray asterisk from Markdown
    emphasis does not make an otherwise correct answer wrong.
    """
    return unicodedata.category(char)[0] in {"P", "S"}


def _strip_edges(token: str) -> str:
    start, end = 0, len(token)
    while start < end and _is_edge_punctuation(token[start]):
        start += 1
    while end > start and _is_edge_punctuation(token[end - 1]):
        end -= 1
    return token[start:end]


def normalize_text(value: str, *, strip_articles: bool = False) -> str:
    """Canonical form of an answer string. See the module docstring for the rules."""
    folded = unicodedata.normalize("NFKC", value).translate(_PUNCTUATION_FOLD).casefold()

    words: list[str] = []
    for token in folded.split():
        trimmed = _strip_edges(token)
        if not trimmed:
            continue
        if strip_articles and trimmed in _ARTICLES:
            continue
        words.append(trimmed)

    return " ".join(words)


def tokenize(value: str, *, strip_articles: bool = False) -> list[str]:
    """Normalised whitespace tokens, for the overlap metrics."""
    normalized = normalize_text(value, strip_articles=strip_articles)
    return normalized.split() if normalized else []


def levenshtein(left: str, right: str) -> int:
    """Edit distance, two-row dynamic programme.

    Inputs longer than :data:`_MAX_DISTANCE_CHARS` are truncated first; see the
    note there for why that costs nothing real.
    """
    left = left[:_MAX_DISTANCE_CHARS]
    right = right[:_MAX_DISTANCE_CHARS]

    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (left_char != right_char),  # substitution
                )
            )
        previous = current
    return previous[-1]


def normalized_levenshtein(left: str, right: str) -> float:
    """Edit distance over the longer string: 0.0 identical, 1.0 nothing in common."""
    if not left and not right:
        return 0.0
    return levenshtein(left, right) / max(len(left), len(right))


def character_error_rate(prediction: str, reference: str) -> float:
    """Edits per reference character.

    Reported as a diagnostic beside exact match on OCR, because "wrong by one
    character" and "wrong entirely" are the same Score and very different
    findings. Not capped at 1.0 — a Model that returned three paragraphs where
    one word was expected has a CER above 1, and flattening that would hide it.
    """
    if not reference:
        return 0.0 if not prediction else 1.0
    return levenshtein(prediction, reference) / len(reference)


def _f1(overlap: int, predicted: int, expected: int) -> float:
    if not overlap:
        return 0.0
    precision = overlap / predicted
    recall = overlap / expected
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str, *, strip_articles: bool = True) -> float:
    """Bag-of-words F1. Partial credit for an answer that is nearly right.

    Multiset intersection, so repeating a correct word does not earn extra
    credit. Articles are dropped by default: "a red car" and "red car" are the
    same answer.
    """
    predicted = Counter(tokenize(prediction, strip_articles=strip_articles))
    expected = Counter(tokenize(reference, strip_articles=strip_articles))
    if not predicted or not expected:
        return 0.0
    overlap = sum((predicted & expected).values())
    return _f1(overlap, sum(predicted.values()), sum(expected.values()))


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def ngram_f1(prediction: str, reference: str, *, max_n: int = 4) -> float:
    """Mean F1 over 1- to ``max_n``-grams.

    A word-order-sensitive overlap score for free text. It is **not** CIDEr:
    CIDEr weights n-grams by inverse document frequency across the whole
    reference corpus, which a per-Sample Scorer cannot see. Naming it after what
    it is avoids implying a comparability with published CIDEr numbers that it
    does not have.
    """
    predicted_tokens = tokenize(prediction)
    expected_tokens = tokenize(reference)
    if not predicted_tokens or not expected_tokens:
        return 0.0

    orders = min(max_n, len(expected_tokens))
    scores: list[float] = []
    for n in range(1, orders + 1):
        predicted = _ngrams(predicted_tokens, n)
        expected = _ngrams(expected_tokens, n)
        if not expected:
            continue
        overlap = sum((predicted & expected).values())
        scores.append(_f1(overlap, max(sum(predicted.values()), 1), sum(expected.values())))

    return sum(scores) / len(scores) if scores else 0.0


def as_alternatives(ground_truth: object) -> list[str]:
    """Ground Truth as a list of equally-correct answers.

    Document-VQA style Datasets carry several human-authored answers per
    question; collapsing them to one would mark a correct Model wrong.
    """
    if isinstance(ground_truth, str):
        return [ground_truth]
    if isinstance(ground_truth, list | tuple):
        return [str(item) for item in ground_truth]
    return [str(ground_truth)]
