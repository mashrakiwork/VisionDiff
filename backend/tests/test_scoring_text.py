"""Normalisation, string metrics and answer extraction.

These are the pieces every Scorer shares, so a mistake here is a mistake in every
metric at once. The cases are written as the questions they answer — "does a
trailing full stop matter", "which number does a reasoning Model mean" — because
that is what a reader needs to check when a Score looks wrong.
"""

from __future__ import annotations

import pytest

from app.scoring.extract import (
    clean_answer_text,
    extract_bbox,
    extract_choice,
    extract_integer,
    extract_json_object,
    extract_number,
    strip_answer_label,
    strip_code_fences,
)
from app.scoring.text import (
    as_alternatives,
    character_error_rate,
    levenshtein,
    ngram_f1,
    normalize_text,
    normalized_levenshtein,
    token_f1,
)

# --- normalisation ------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello, World!", "hello world"),
        ("  spaced   out  ", "spaced out"),
        ('"quoted"', "quoted"),
        ("Trailing period.", "trailing period"),
        ("MiXeD CaSe", "mixed case"),
        ("", ""),
        ("...", ""),
    ],
)
def test_normalize_text_strips_case_and_edge_punctuation(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_normalize_text_keeps_punctuation_inside_a_token() -> None:
    """The rule that makes a misread price still wrong.

    Stripping punctuation everywhere would turn '12.50' into '1250', which is
    exactly the transcription error the OCR dataset is built to catch.
    """
    assert normalize_text("£12.50") == "12.50"
    assert normalize_text("12.50") != normalize_text("1250")
    assert normalize_text("co-operative") == "co-operative"


def test_normalize_text_folds_unicode_width_and_quotes() -> None:
    # The ambiguous-character lint is exactly what is under test here: a Model
    # that emitted full-width digits or a typographic apostrophe gave the same
    # answer as one that did not, and NFKC is what makes them equal.
    assert normalize_text("４２") == "42"  # noqa: RUF001
    assert normalize_text("it’s") == normalize_text("it's")  # noqa: RUF001


def test_normalize_text_strips_articles_only_when_asked() -> None:
    assert normalize_text("a red car") == "a red car"
    assert normalize_text("a red car", strip_articles=True) == "red car"
    assert normalize_text("The Answer", strip_articles=True) == "answer"


# --- distances ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "distance"),
    [
        ("", "", 0),
        ("abc", "abc", 0),
        ("abc", "", 3),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
    ],
)
def test_levenshtein(left: str, right: str, distance: int) -> None:
    assert levenshtein(left, right) == distance


def test_levenshtein_is_symmetric() -> None:
    assert levenshtein("invoice", "invoce") == levenshtein("invoce", "invoice")


def test_normalized_levenshtein_divides_by_the_longer_string() -> None:
    assert normalized_levenshtein("abcd", "abcx") == pytest.approx(0.25)
    assert normalized_levenshtein("", "") == 0.0
    assert normalized_levenshtein("abc", "xyz") == 1.0


def test_character_error_rate_is_not_capped() -> None:
    """A Model that answered with a paragraph has a CER above one.

    Clamping it to 1.0 would make "wrote an essay" indistinguishable from "read
    every character wrong", and telling those apart is the whole reason CER is
    reported next to a binary score.
    """
    assert character_error_rate("ab", "abcd") == pytest.approx(0.5)
    assert character_error_rate("the text in the image reads ab", "ab") > 1.0
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("anything", "") == 1.0


# --- overlap metrics ----------------------------------------------------------


def test_token_f1_gives_partial_credit() -> None:
    assert token_f1("a red car", "red car") == pytest.approx(1.0)  # articles dropped
    assert token_f1("red car", "blue car") == pytest.approx(0.5)
    assert token_f1("nothing alike", "totally different") == 0.0


def test_token_f1_does_not_reward_repetition() -> None:
    """Multiset intersection: saying 'car' three times is not three hits."""
    assert token_f1("car car car", "car") < 1.0


def test_ngram_f1_is_word_order_sensitive() -> None:
    same_words_different_order = ngram_f1("cat sat on the mat", "mat the on sat cat")
    identical = ngram_f1("cat sat on the mat", "cat sat on the mat")
    assert identical == pytest.approx(1.0)
    assert same_words_different_order < identical


def test_ngram_f1_handles_references_shorter_than_max_n() -> None:
    assert ngram_f1("a dog", "a dog") == pytest.approx(1.0)


def test_as_alternatives_accepts_one_answer_or_several() -> None:
    assert as_alternatives("only") == ["only"]
    assert as_alternatives(["one", "two"]) == ["one", "two"]
    assert as_alternatives(42) == ["42"]


# --- extraction ---------------------------------------------------------------


def test_strip_code_fences_unwraps_only_a_fenced_block() -> None:
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences("plain text") == "plain text"


def test_strip_answer_label_removes_a_leading_label() -> None:
    assert strip_answer_label("The answer is 42") == "42"
    assert strip_answer_label("Answer: 42") == "42"
    assert strip_answer_label("Total = 42") == "42"
    # Not a label, just a sentence that happens to contain the word.
    assert strip_answer_label("42 is the answer") == "42 is the answer"


def test_clean_answer_text_removes_formatting_but_not_prose() -> None:
    assert clean_answer_text('  "PLATE 7X-4482"  ') == "PLATE 7X-4482"
    assert clean_answer_text("The text reads PLATE 7X-4482") == "The text reads PLATE 7X-4482"


def test_extract_number_takes_the_last_number() -> None:
    """Reasoning Models restate the inputs and conclude with the answer."""
    assert extract_number("The March bar is 40 and February is 25, so the answer is 15") == 15.0
    assert extract_number("42") == 42.0
    assert extract_number("There are 4 red circles.") == 4.0


def test_extract_number_handles_separators_and_signs() -> None:
    assert extract_number("1,234.50") == 1234.50
    assert extract_number("-3") == -3.0
    assert extract_number("+7") == 7.0


def test_extract_number_reads_spelled_out_counts() -> None:
    assert extract_number("There are three circles.") == 3.0
    assert extract_number("None at all") == 0.0


def test_extract_number_returns_none_when_there_is_no_number() -> None:
    assert extract_number("I cannot tell from this image.") is None


def test_extract_integer_refuses_a_fractional_count() -> None:
    """4.5 is not a miscount; it is not a count. Rounding would invent an answer."""
    assert extract_integer("4.0") == 4
    assert extract_integer("4") == 4
    assert extract_integer("4.5") is None


def test_extract_json_object_handles_fences_and_prose() -> None:
    assert extract_json_object('```json\n{"total": "12.50"}\n```') == {"total": "12.50"}
    assert extract_json_object('Here you go: {"total": "12.50"} — hope that helps') == {
        "total": "12.50"
    }
    assert extract_json_object("no json here") is None
    assert extract_json_object('{"broken": ') is None


def test_extract_json_object_survives_a_brace_inside_a_string() -> None:
    """A regex would truncate here and turn a correct extraction into a failure."""
    payload = '{"vendor_name": "Acme {Holdings} Ltd", "total": "10.00"}'
    assert extract_json_object(payload) == {"vendor_name": "Acme {Holdings} Ltd", "total": "10.00"}


def test_extract_json_object_ignores_a_non_object_top_level() -> None:
    assert extract_json_object("[1, 2, 3]") is None


# --- choices ------------------------------------------------------------------

CHOICES = ["a red car", "a blue bicycle", "a green truck"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("a red car", "a red car"),
        ("B", "a blue bicycle"),
        ("(C)", "a green truck"),
        ("b) a blue bicycle", "a blue bicycle"),
        ("The answer is a green truck.", "a green truck"),
    ],
)
def test_extract_choice_resolves_the_common_shapes(reply: str, expected: str) -> None:
    assert extract_choice(reply, CHOICES) == expected


def test_extract_choice_refuses_an_ambiguous_reply() -> None:
    """'Not A, but B' must not resolve to whichever option was met first."""
    assert extract_choice("It is not a red car, it is a blue bicycle", CHOICES) is None


def test_extract_choice_returns_none_when_nothing_matches() -> None:
    assert extract_choice("a purple aeroplane", CHOICES) is None
    assert extract_choice("Z", CHOICES) is None
    assert extract_choice("anything", []) is None


# --- bounding boxes -----------------------------------------------------------


def test_extract_bbox_accepts_normalised_and_thousand_grid_boxes() -> None:
    assert extract_bbox("[0.1, 0.2, 0.5, 0.6]") == [0.1, 0.2, 0.5, 0.6]
    assert extract_bbox("<box>100,200,500,600</box>") == [0.1, 0.2, 0.5, 0.6]


def test_extract_bbox_refuses_what_it_cannot_place() -> None:
    assert extract_bbox("0.1, 0.2") is None
    # Pixel coordinates: unrecoverable without the image size the Scorer never sees.
    assert extract_bbox("[120, 340, 1600, 1800]") is None
