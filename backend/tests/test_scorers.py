"""Each Scorer against the kind of output a Model actually produces.

The Ground Truth shapes and prompts here are taken from the bundled generators in
``app.datasets.builtin``, so these are the exact comparisons a real Run performs.
The chatty replies are the point: a Scorer that only handles a bare answer works
in a test and fails on the first Model that says "There are four."
"""

from __future__ import annotations

import pytest

from app.core.glossary import ScoreOutcome, TaskType
from app.scoring import score_prediction


def score(task_type: TaskType, output: str, truth: object, choices: list[str] | None = None):  # type: ignore[no-untyped-def]
    return score_prediction(
        task_type=task_type, raw_output=output, ground_truth=truth, choices=choices
    )


# --- shared behaviour ---------------------------------------------------------


@pytest.mark.parametrize("task_type", list(TaskType))
def test_every_scorer_fails_an_empty_output_without_raising(task_type: TaskType) -> None:
    """A refusal, a timeout mid-stream and whitespace all reach the Scorers."""
    result = score(task_type, "   ", _ground_truth_for(task_type), _choices_for(task_type))
    assert result.score == 0.0
    assert result.outcome is ScoreOutcome.FAIL
    assert result.detail["reason"] == "empty output"


@pytest.mark.parametrize("task_type", list(TaskType))
def test_every_scorer_records_its_name_and_version(task_type: TaskType) -> None:
    result = score(task_type, "anything", _ground_truth_for(task_type), _choices_for(task_type))
    assert result.scorer_name
    assert result.scorer_version >= 1


def _ground_truth_for(task_type: TaskType) -> object:
    return {
        TaskType.OCR_TEXT: "PLATE 7X-4482",
        TaskType.DOC_VQA: "Jane Smith",
        TaskType.CHART_QA: 40,
        TaskType.COUNTING: 4,
        TaskType.VQA_MCQ: "a red car",
        TaskType.VQA_OPEN: "a red car",
        TaskType.CAPTION: "a red car parked on a street",
        TaskType.JSON_EXTRACT: {"total": "12.50"},
        TaskType.GROUNDING_BBOX: [0.1, 0.2, 0.5, 0.6],
    }[task_type]


def _choices_for(task_type: TaskType) -> list[str] | None:
    return ["a red car", "a blue bicycle"] if task_type is TaskType.VQA_MCQ else None


# --- ocr_text -----------------------------------------------------------------


def test_ocr_accepts_case_and_trailing_punctuation_differences() -> None:
    result = score(TaskType.OCR_TEXT, "plate 7x-4482.", "PLATE 7X-4482")
    assert result.score == 1.0
    assert result.outcome is ScoreOutcome.PASS


def test_ocr_rejects_a_wrapped_answer_but_records_how_close_it_was() -> None:
    """Following 'reply with the text only' is part of what OCR measures.

    The Score is zero, but CER shows the transcription itself was right, which is
    the difference between a formatting problem and a reading problem.
    """
    result = score(TaskType.OCR_TEXT, "The text reads PLATE 7X-4482", "PLATE 7X-4482")
    assert result.score == 0.0
    assert 0.0 < result.detail["character_error_rate"] < 2.0


def test_ocr_reports_a_one_character_misread() -> None:
    result = score(TaskType.OCR_TEXT, "PLATE 7X-4483", "PLATE 7X-4482")
    assert result.score == 0.0
    # One edit over thirteen reference characters. Details are rounded to four
    # decimal places on the way into the Prediction row, hence the tolerance.
    assert result.detail["character_error_rate"] == pytest.approx(
        1 / len("plate 7x-4482"), abs=1e-4
    )


def test_ocr_unwraps_quotes_and_fences() -> None:
    assert score(TaskType.OCR_TEXT, '"PLATE 7X-4482"', "PLATE 7X-4482").score == 1.0
    assert score(TaskType.OCR_TEXT, "```\nPLATE 7X-4482\n```", "PLATE 7X-4482").score == 1.0


# --- counting -----------------------------------------------------------------


@pytest.mark.parametrize("reply", ["4", "There are 4 red circles.", "four", "Answer: 4"])
def test_counting_accepts_the_common_phrasings(reply: str) -> None:
    assert score(TaskType.COUNTING, reply, 4).score == 1.0


def test_counting_flags_an_off_by_one_miscount() -> None:
    """The characteristic failure of a Model that found the objects and lost one."""
    result = score(TaskType.COUNTING, "5", 4)
    assert result.score == 0.0
    assert result.detail["off_by_one"] is True
    assert result.detail["error"] == 1


def test_counting_distinguishes_a_bad_count_from_no_count() -> None:
    wrong = score(TaskType.COUNTING, "11", 4)
    assert wrong.detail["off_by_one"] is False
    assert wrong.detail["absolute_error"] == 7

    unparsed = score(TaskType.COUNTING, "I cannot tell.", 4)
    assert unparsed.detail["reason"] == "no whole number in output"
    assert unparsed.parsed is None


def test_counting_reads_the_conclusion_not_the_restated_question() -> None:
    reply = "Looking at the 12 shapes in total, 4 of them are red circles."
    assert score(TaskType.COUNTING, reply, 4).score == 1.0


# --- chart_qa -----------------------------------------------------------------


def test_chart_lookup_allows_five_percent() -> None:
    """Reading an unlabelled axis is estimation; ChartQA's tolerance says so."""
    assert score(TaskType.CHART_QA, "41", 40).score == 1.0  # 2.5% out
    assert score(TaskType.CHART_QA, "43", 40).score == 0.0  # 7.5% out


def test_chart_zero_falls_back_to_exact_match() -> None:
    assert score(TaskType.CHART_QA, "0", 0).score == 1.0
    assert score(TaskType.CHART_QA, "1", 0).score == 0.0


def test_chart_argmax_is_compared_as_text() -> None:
    assert score(TaskType.CHART_QA, "March", "March").score == 1.0
    assert score(TaskType.CHART_QA, "march.", "March").score == 1.0
    assert score(TaskType.CHART_QA, "April", "March").score == 0.0


def test_chart_reports_relative_error_for_a_near_miss() -> None:
    result = score(TaskType.CHART_QA, "43", 40)
    assert result.detail["relative_error"] == pytest.approx(0.075)
    assert result.detail["comparison"] == "numeric"


def test_chart_treats_a_numeric_string_ground_truth_as_numeric() -> None:
    """An imported dataset may quote its numbers; that is still a numeric question."""
    result = score(TaskType.CHART_QA, "41", "40")
    assert result.score == 1.0
    assert result.detail["comparison"] == "numeric"


# --- json_extract -------------------------------------------------------------

INVOICE = {
    "invoice_number": "INV-2026-0042",
    "invoice_date": "2026-03-14",
    "vendor_name": "Northwind Optics Ltd",
    "currency": "EUR",
    "total": "1234.50",
}


def test_json_extract_scores_a_perfect_extraction() -> None:
    reply = (
        '```json\n{"invoice_number": "INV-2026-0042", "invoice_date": "2026-03-14", '
        '"vendor_name": "Northwind Optics Ltd", "currency": "EUR", "total": "1234.50"}\n```'
    )
    result = score(TaskType.JSON_EXTRACT, reply, INVOICE)
    assert result.score == 1.0
    assert result.outcome is ScoreOutcome.PASS


def test_json_extract_compares_numbers_by_value_not_spelling() -> None:
    """'1,234.50' and 1234.5 are the same total written three ways."""
    reply = '{"total": "1,234.50"}'
    assert score(TaskType.JSON_EXTRACT, reply, {"total": "1234.50"}).score == 1.0
    assert score(TaskType.JSON_EXTRACT, '{"total": 1234.5}', {"total": "1234.50"}).score == 1.0


def test_json_extract_gives_partial_credit_but_does_not_pass() -> None:
    """Four of five fields is a real difference in Score and still not a usable record."""
    reply = (
        '{"invoice_number": "INV-2026-0042", "invoice_date": "2026-03-14", '
        '"vendor_name": "Northwind Optics Ltd", "currency": "EUR", "total": "99.00"}'
    )
    result = score(TaskType.JSON_EXTRACT, reply, INVOICE)
    assert result.score == pytest.approx(0.8)
    assert result.outcome is ScoreOutcome.FAIL
    assert result.detail["fields"]["total"]["hit"] is False
    assert result.detail["fields"]["currency"]["hit"] is True


def test_json_extract_penalises_invented_fields_through_precision() -> None:
    reply = '{"total": "12.50", "confidence": "high", "notes": "clear scan"}'
    result = score(TaskType.JSON_EXTRACT, reply, {"total": "12.50"})
    assert result.detail["recall"] == 1.0
    assert result.detail["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert result.detail["extra_fields"] == ["confidence", "notes"]


def test_json_extract_separates_a_parse_failure_from_a_wrong_answer() -> None:
    result = score(TaskType.JSON_EXTRACT, "The total is 12.50.", {"total": "12.50"})
    assert result.score == 0.0
    assert result.detail["parse_failed"] is True


def test_json_extract_lists_missing_fields() -> None:
    result = score(TaskType.JSON_EXTRACT, '{"total": "1234.50"}', INVOICE)
    assert result.detail["missing_fields"] == [
        "currency",
        "invoice_date",
        "invoice_number",
        "vendor_name",
    ]


# --- doc_vqa ------------------------------------------------------------------


def test_anls_absorbs_punctuation_before_it_ever_reaches_the_distance() -> None:
    """'Dr Jane Smith' and 'Dr. Jane Smith' are equal after normalisation.

    Worth pinning: it means ANLS's tolerance is spent on genuine transcription
    differences rather than on punctuation the shared normaliser already handles.
    """
    result = score(TaskType.DOC_VQA, "Dr Jane Smith", "Dr. Jane Smith")
    assert result.score == 1.0


def test_anls_gives_partial_credit_for_a_near_miss() -> None:
    result = score(TaskType.DOC_VQA, "Jane Smyth", "Jane Smith")
    assert result.outcome is ScoreOutcome.PASS
    assert 0.5 < result.score < 1.0


def test_anls_scores_zero_past_the_threshold() -> None:
    """No partial credit for text that merely resembles the answer."""
    result = score(TaskType.DOC_VQA, "John Brown", "Dr. Jane Smith")
    assert result.score == 0.0
    assert result.outcome is ScoreOutcome.FAIL


def test_anls_takes_the_best_of_several_accepted_answers() -> None:
    result = score(TaskType.DOC_VQA, "14 March 2026", ["14/03/2026", "14 March 2026"])
    assert result.score == 1.0
    assert result.detail["matched_reference"] == "14 March 2026"
    assert result.detail["accepted_answers"] == 2


# --- vqa_mcq ------------------------------------------------------------------


def test_mcq_resolves_a_letter_and_a_verbatim_option() -> None:
    choices = ["a red car", "a blue bicycle", "a green truck"]
    assert score(TaskType.VQA_MCQ, "B", "a blue bicycle", choices).score == 1.0
    assert score(TaskType.VQA_MCQ, "a blue bicycle", "a blue bicycle", choices).score == 1.0


def test_mcq_separates_a_wrong_pick_from_an_unresolvable_reply() -> None:
    choices = ["a red car", "a blue bicycle"]
    wrong = score(TaskType.VQA_MCQ, "A", "a blue bicycle", choices)
    assert wrong.score == 0.0
    assert wrong.parsed == "a red car"

    unresolved = score(TaskType.VQA_MCQ, "a purple aeroplane", "a blue bicycle", choices)
    assert unresolved.detail["reason"] == "no option could be resolved"
    assert unresolved.parsed is None


# --- vqa_open -----------------------------------------------------------------


def test_open_answer_passes_only_on_exact_match_but_scores_partial_overlap() -> None:
    exact = score(TaskType.VQA_OPEN, "a red car", "red car")
    assert exact.score == 1.0
    assert exact.detail["exact_match"] is True

    partial = score(TaskType.VQA_OPEN, "red truck", "red car")
    assert 0.0 < partial.score < 1.0
    assert partial.outcome is ScoreOutcome.FAIL


def test_open_answer_accepts_any_of_several_answers() -> None:
    result = score(TaskType.VQA_OPEN, "bicycle", ["bike", "bicycle"])
    assert result.score == 1.0
    assert result.detail["matched_reference"] == "bicycle"


# --- caption ------------------------------------------------------------------


def test_caption_scores_overlap_and_is_labelled_as_unjudged() -> None:
    result = score(
        TaskType.CAPTION,
        "a red car parked on a street",
        "a red car parked on a street",
    )
    assert result.score == pytest.approx(1.0)
    assert result.detail["judged"] is False
    assert result.detail["metric"] == "ngram_f1_1_to_4"


def test_caption_fails_an_unrelated_description() -> None:
    result = score(TaskType.CAPTION, "two dogs in a field", "a red car parked on a street")
    assert result.outcome is ScoreOutcome.FAIL


# --- grounding_bbox -----------------------------------------------------------


def test_iou_passes_a_well_placed_box_and_reports_the_overlap() -> None:
    result = score(TaskType.GROUNDING_BBOX, "[0.1, 0.2, 0.5, 0.6]", [0.1, 0.2, 0.5, 0.6])
    assert result.score == pytest.approx(1.0)
    assert result.outcome is ScoreOutcome.PASS


def test_iou_fails_a_box_below_the_threshold() -> None:
    result = score(TaskType.GROUNDING_BBOX, "[0.4, 0.5, 0.8, 0.9]", [0.1, 0.2, 0.5, 0.6])
    assert result.outcome is ScoreOutcome.FAIL
    assert 0.0 < result.score < 0.5


def test_iou_is_zero_for_disjoint_boxes() -> None:
    result = score(TaskType.GROUNDING_BBOX, "[0.7, 0.7, 0.9, 0.9]", [0.1, 0.2, 0.5, 0.6])
    assert result.score == 0.0


def test_iou_accepts_corners_given_in_either_order() -> None:
    """A box emitted bottom-right first has still located the object."""
    result = score(TaskType.GROUNDING_BBOX, "[0.5, 0.6, 0.1, 0.2]", [0.1, 0.2, 0.5, 0.6])
    assert result.score == pytest.approx(1.0)
