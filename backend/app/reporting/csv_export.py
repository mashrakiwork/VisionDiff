"""The Report as one row per Sample, for a spreadsheet.

CSV is the format you reach for when the question is *"which of these did the
candidate break, and what did it say instead"* and the tool for answering it is a
pivot table. So the shape is deliberately flat and deliberately long: one row per
Sample, both sides' answers side by side, no header block, no summary rows.

**No summary section.** A CSV with a preamble is not a CSV — every reader that
matters treats the first line as the header, and a five-line verdict above it
turns the file into something that has to be hand-edited before it opens. The
Verdict, the interval and the Matrix live in the JSON and the HTML, both of which
can hold structure. This file holds the evidence they are computed from.

**Raw output travels in full.** It is the column most likely to contain commas,
quotes and newlines, which is exactly what :mod:`csv` exists to quote correctly;
truncating it to keep the file tidy would remove the one thing a per-Sample
export is for.

**CRLF and a UTF-8 BOM.** Both concessions to Excel, which is where this file is
going to be opened. Without the BOM it renders any non-ASCII Model output as
mojibake, and the Runs that produce non-ASCII output are exactly the interesting
ones.
"""

from __future__ import annotations

import csv
import io

from app.reporting.document import ReportAnswer, ReportDocument, render_value

#: Written ahead of the header so Excel detects UTF-8. Every other reader either
#: strips it or shows one stray character in the first cell name; Excel garbles
#: the whole file without it, and Excel is the audience.
BOM = "﻿"

_HEADER = (
    "sample_id",
    "ordinal",
    "task_type",
    "difficulty",
    "transition",
    "prompt",
    "ground_truth",
    "image",
    "baseline_score",
    "candidate_score",
    "score_delta",
    "baseline_outcome",
    "candidate_outcome",
    "baseline_output",
    "candidate_output",
    "baseline_parsed",
    "candidate_parsed",
    "baseline_scorer",
    "candidate_scorer",
    "baseline_latency_ms",
    "candidate_latency_ms",
    "latency_delta_ms",
    "baseline_ttft_ms",
    "candidate_ttft_ms",
    "baseline_tokens_out",
    "candidate_tokens_out",
    "baseline_error",
    "candidate_error",
)


def render_csv(document: ReportDocument) -> str:
    """One row per Sample, in evaluation order."""
    buffer = io.StringIO()
    # `csv` writes its own line terminator, so the file object must not translate
    # newlines a second time — that is what produces the classic blank row
    # between every record.
    writer = csv.writer(buffer, lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(_HEADER)

    for sample in document.samples:
        base, cand = sample.baseline, sample.candidate
        writer.writerow(
            (
                sample.sample_id,
                sample.ordinal,
                sample.task_type,
                sample.difficulty,
                sample.transition,
                sample.prompt,
                render_value(sample.ground_truth),
                sample.images[0] if sample.images else "",
                sample.baseline_score,
                sample.candidate_score,
                sample.score_delta,
                _field(base, "outcome"),
                _field(cand, "outcome"),
                _field(base, "raw_output"),
                _field(cand, "raw_output"),
                _parsed(base),
                _parsed(cand),
                _field(base, "scorer_name"),
                _field(cand, "scorer_name"),
                _field(base, "latency_ms"),
                _field(cand, "latency_ms"),
                sample.latency_delta_ms,
                _field(base, "ttft_ms"),
                _field(cand, "ttft_ms"),
                _field(base, "tokens_out"),
                _field(cand, "tokens_out"),
                _field(base, "error_message"),
                _field(cand, "error_message"),
            )
        )

    return BOM + buffer.getvalue()


def _field(answer: ReportAnswer | None, name: str) -> object:
    """One column, or an empty cell when that side's Run has been deleted.

    Empty rather than ``0`` or ``"missing"``: a spreadsheet averages a zero and
    ignores a blank, and averaging a deleted Run's latency into a mean would be a
    quiet lie in exactly the tool people take these numbers to.
    """
    return "" if answer is None else getattr(answer, name)


def _parsed(answer: ReportAnswer | None) -> str:
    return "" if answer is None else render_value(answer.parsed_output)
