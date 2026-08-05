"""The shape of a Comparison Report, once.

Every export format renders *this* structure. HTML, JSON and CSV therefore cannot
disagree about what a Report contains — a fix to one is a fix to all three, and a
reader comparing the HTML against the CSV is looking at the same numbers rather
than at two independent assemblies of them.

The document is a pure function of stored rows. It holds no derived judgement
that is not already in the database, with two deliberate exceptions, both
recorded rather than hidden:

``generated_at``
    When the file was written. Provenance about the *file*, not the measurement,
    and the only field that changes between two exports of one Comparison.

``verdict_summary`` and ``discordant_p_value``
    Re-derived from the stored interval and the stored Matrix counts on each
    export. Both are deterministic functions of columns that *are* stored, which
    is why they are computed rather than persisted — a stored copy could drift
    out of step with the counts it describes.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict

#: Bumped when the JSON export's shape changes incompatibly. Consumers read it
#: first; a Report with no ``schema_version`` predates the field and does not
#: exist, because it has been present since the first export ever written.
SCHEMA_VERSION = 1

_NS = ConfigDict(protected_namespaces=())


class ReportAnswer(BaseModel):
    """One Model's answer to one Sample, exactly as it was recorded.

    ``raw_output`` and ``parsed_output`` both travel, because the first question
    about a wrong answer is always whether the Model was wrong or the Scorer's
    parser was, and a Report that carried only the Score cannot settle it.
    """

    raw_output: str
    parsed_output: Any
    score: float
    outcome: str
    scorer_name: str
    score_detail: dict[str, Any]
    latency_ms: float
    ttft_ms: float
    tokens_out: int
    error_message: str


class ReportSample(BaseModel):
    """One Sample's Transition, with both answers and its Ground Truth."""

    sample_id: str
    ordinal: int
    task_type: str
    difficulty: str
    prompt: str
    ground_truth: Any
    #: Paths relative to the Dataset directory. The HTML export embeds the image
    #: itself; JSON and CSV carry the path, since neither is meant to be opened
    #: away from the Dataset that produced it.
    images: list[str]

    transition: str
    baseline_score: float
    candidate_score: float
    score_delta: float
    latency_delta_ms: float

    #: ``None`` when that side's Run has been deleted. The Transition survives —
    #: it stays true of the measurement that was taken — and the Report shows it
    #: with the answer missing rather than hiding the Sample.
    baseline: ReportAnswer | None
    candidate: ReportAnswer | None


class ReportSide(BaseModel):
    """One Run, as the Report describes it: identity, conditions and results."""

    model_config = _NS

    run_id: str
    short_id: str
    role: str
    #: Whether this side was a Run that already existed rather than one this
    #: Comparison executed. It is the single most important caveat on a Verdict:
    #: two Runs recorded weeks apart saw whatever the machine was doing then.
    reused: bool
    status: str
    fingerprint: str
    run_seq: int

    model_key: str
    model_display_name: str
    model_publisher: str
    model_architecture: str
    model_quantization: str
    model_params: str
    model_size_bytes: int

    #: Every decode parameter that was sent, including the inert ones. An omitted
    #: parameter is not a neutral one; it is a local setting impersonating a
    #: constant, which is exactly what a Report exists to rule out.
    conditions: dict[str, Any]

    mean_score: float
    pass_count: int
    fail_count: int
    error_count: int
    mean_latency_ms: float
    mean_ttft_ms: float
    mean_tokens_per_second: float
    total_wall_clock_ms: float
    peak_vram_bytes: int

    scorecard: dict[str, Any]
    #: Hardware and software as probed at execution time.
    environment: dict[str, Any]

    started_at: str | None
    completed_at: str | None


class ReportMatrix(BaseModel):
    """The Regression Matrix, plus the test that belongs beside it."""

    both_pass: int
    both_fail: int
    fixed: int
    broke: int
    paired: int
    discordant: int
    #: Two-sided exact McNemar over ``fixed`` against ``broke``. A different
    #: question from the confidence interval: that one asks how far the mean
    #: Score could have moved, this asks whether the split between what the
    #: Candidate fixed and what it broke is more lopsided than a coin.
    discordant_p_value: float


class ReportStatistics(BaseModel):
    """The interval the Verdict was read off, and how it was obtained."""

    score_delta: float
    ci_low: float
    ci_high: float
    ci_confidence: float
    bootstrap_iterations: int
    #: Paired Samples. ``[-0.03, +0.05]`` means something different at n=12.
    n: int
    method: str


class ReportDataset(BaseModel):
    """What was measured, and under whose licence."""

    slug: str
    version: str
    name: str
    description: str
    sample_count: int
    #: SHA-256 over the manifest and every Sample, image hashes included. Mixed
    #: into both Runs' Fingerprints, so an edited answer key invalidates them.
    content_hash: str
    license_name: str
    license_url: str
    attribution: str
    source_url: str


class ReportDocument(BaseModel):
    """Everything a Comparison Report says, in one structure."""

    model_config = _NS

    schema_version: int = SCHEMA_VERSION
    generator: str
    generated_at: str

    comparison_id: str
    #: The first eight characters of ``comparison_id``, the handle shown on every
    #: screen this Comparison appears on. Carried so a printed Report can be
    #: matched back to the row it came from.
    comparison_short_id: str
    fingerprint: str
    run_seq: int
    status: str
    created_at: str
    started_at: str | None
    completed_at: str | None

    verdict: str
    #: The Verdict with its interval and denominator attached, as one sentence.
    #: Rendered verbatim wherever the word appears, so the evidence travels with
    #: it — a Verdict quoted alone is the unfalsifiable claim this tool replaces.
    verdict_summary: str

    statistics: ReportStatistics
    matrix: ReportMatrix
    dataset: ReportDataset

    baseline: ReportSide | None
    candidate: ReportSide | None

    #: Whether both sides decoded identically, and which parameters did not.
    conditions_match: bool
    condition_differences: list[str]

    samples: list[ReportSample]

    #: Sample ids only one side answered, so they were excluded from the pairing.
    #: Reported rather than dropped: a Verdict over 60 of 120 Samples is a
    #: different claim from one over all of them.
    unpaired_sample_ids: list[str]

    def title(self) -> str:
        baseline = self.baseline.model_display_name if self.baseline else "deleted run"
        candidate = self.candidate.model_display_name if self.candidate else "deleted run"
        return f"{baseline} vs {candidate} · {self.dataset.slug}"

    def filename_stem(self) -> str:
        """A filesystem-safe basename for the downloaded file.

        Built from the Dataset and the two Run handles rather than from Model
        names, which contain slashes and colons. The handles are also what
        identifies a side on the Runs page, so a downloaded file can be traced
        back to the Runs behind it.
        """
        parts = [
            "visiondiff",
            self.dataset.slug,
            self.baseline.short_id if self.baseline else "deleted",
            self.candidate.short_id if self.candidate else "deleted",
        ]
        return "-".join(_slugify(part) for part in parts)


def _slugify(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_." else "-" for char in value)
    return cleaned.strip("-") or "report"


def render_value(value: object) -> str:
    """A Ground Truth or a parsed output as one readable string.

    Shared by every export so the same answer key reads the same way in the HTML
    and in the CSV. Objects and lists become compact JSON rather than a Python
    repr: a ``json_extract`` answer key *is* JSON, and single-quoted keys with
    ``None`` in them would be a different thing wearing its clothes.
    """
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, bool | int | float):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):  # pragma: no cover - stored values are JSON already.
        return str(value)
