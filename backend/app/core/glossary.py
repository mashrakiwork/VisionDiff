"""Canonical VisionDiff vocabulary.

Every term the product uses is defined exactly once, here. Database columns, API
schemas, generated TypeScript types and UI labels all derive from these enums, so
a rename in this file propagates everywhere and there is no second place where a
synonym can drift in.

See ``docs/PLAN.md`` §1 for the prose glossary.
"""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    """What a Sample asks a Model to do. Determines which Scorer applies."""

    OCR_TEXT = "ocr_text"
    """Transcribe text visible in the image."""

    DOC_VQA = "doc_vqa"
    """Answer a question about a document page."""

    CHART_QA = "chart_qa"
    """Answer a question requiring a chart to be read."""

    COUNTING = "counting"
    """Count instances of something in the image."""

    VQA_MCQ = "vqa_mcq"
    """Answer a multiple-choice question about the image."""

    VQA_OPEN = "vqa_open"
    """Answer an open-ended question about the image."""

    CAPTION = "caption"
    """Describe the image in free text."""

    JSON_EXTRACT = "json_extract"
    """Extract structured fields from the image as JSON."""

    GROUNDING_BBOX = "grounding_bbox"
    """Locate a described object and return a bounding box."""


class RunStatus(StrEnum):
    """Lifecycle of a single Run. See ``app.runs.orchestrator``."""

    QUEUED = "queued"
    PREFLIGHT = "preflight"
    LOADING = "loading"
    WARMING_UP = "warming_up"
    INFERRING = "inferring"
    UNLOADING = "unloading"
    SCORING = "scoring"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_RUN_STATUSES


_TERMINAL_RUN_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED})


class ComparisonStatus(StrEnum):
    """Lifecycle of a Comparison, which supervises two sequential Runs."""

    QUEUED = "queued"
    RUNNING_BASELINE = "running_baseline"
    RUNNING_CANDIDATE = "running_candidate"
    DIFFING = "diffing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_COMPARISON_STATUSES


_TERMINAL_COMPARISON_STATUSES = frozenset(
    {ComparisonStatus.COMPLETED, ComparisonStatus.FAILED, ComparisonStatus.CANCELLED}
)


class Role(StrEnum):
    """Which side of a Comparison a Model occupies.

    The Baseline/Candidate framing is what makes "regression or improvement" a
    well-defined question rather than a matter of opinion.
    """

    BASELINE = "baseline"
    CANDIDATE = "candidate"


class Transition(StrEnum):
    """Per-Sample outcome when Baseline and Candidate results are compared.

    These four values are the cells of the Regression Matrix, the hero visual of
    the Comparison Report.
    """

    BOTH_PASS = "both_pass"
    """Neither model regressed; both answered correctly."""

    BOTH_FAIL = "both_fail"
    """Neither model handled the Sample. Shared blind spot."""

    FIXED = "fixed"
    """Baseline failed, Candidate passed. Evidence of improvement."""

    BROKE = "broke"
    """Baseline passed, Candidate failed. Evidence of regression."""


class Verdict(StrEnum):
    """Overall outcome of a Comparison.

    Assigned from a bootstrap confidence interval on the score delta, never from
    a raw mean difference: on a 120-Sample Dataset a two-point gap is noise, and
    reporting it as a winner would be dishonest.
    """

    IMPROVEMENT = "improvement"
    """CI lower bound > 0."""

    REGRESSION = "regression"
    """CI upper bound < 0."""

    NO_CHANGE = "no_change"
    """CI straddles zero. No statistically significant difference."""


class FitVerdict(StrEnum):
    """Whether this machine can run a given Model at a given configuration."""

    GREEN = "green"
    """Fits in free VRAM with headroom. Full GPU offload."""

    AMBER = "amber"
    """Requires partial CPU offload. Will run, but substantially slower."""

    RED = "red"
    """Exceeds VRAM and system RAM. Blocked."""

    UNKNOWN = "unknown"
    """Hardware could not be probed, or the Model's size is unknown."""


class ScoreOutcome(StrEnum):
    """Pass/fail projection of a continuous Score, used to build Transitions."""

    PASS = "pass"
    FAIL = "fail"


class ReasoningEffort(StrEnum):
    """How hard a Model is asked to think before it answers. A Run condition.

    These are **LM Studio's own values**, not a vocabulary of ours: sending
    anything outside this set returns 400 with *"Supported values: none, minimal,
    low, medium, high, xhigh"*. They are reproduced verbatim rather than mapped
    onto a tidier on/off pair, because a mapping we invented would be one more
    thing that can silently disagree with the server.

    What a Model does with a value is the Model's business. LM Studio reports the
    granularity it actually honours as ``capabilities.reasoning.allowed_options``;
    Gemma 4 26B A4B offers only ``off`` and ``on``, so everything above ``none``
    collapses to "think". Measured on one ``count-mini`` Sample at temperature 0:
    ``none`` answered correctly in 2 tokens and 1 second, while ``low`` spent its
    entire 2500-token budget thinking and never answered at all.

    Which of those is the fair test of a Model's *vision* is a real question, and
    it is the user's to answer per Run rather than ours to settle in a default.
    """

    DEFAULT = "default"
    """Leave it to the Model. Nothing is sent, LM Studio applies the Model's own
    default, and that default is recorded in the Run's environment — so a Report
    can still state what was in force rather than shrugging."""

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"


class ApiSurface(StrEnum):
    """Which LM Studio integration path produced a piece of data.

    Recorded per request so a Comparison Report can state exactly how its numbers
    were obtained, and so fallbacks are visible rather than silent.
    """

    REST_V1 = "rest_v1"
    REST_V0 = "rest_v0"
    CLI = "cli"


#: Scorers are versioned; bumping one must invalidate cached Runs that used it.
#: This constant is mixed into every Run Fingerprint (see ``app.runs.fingerprint``).
SCORER_REGISTRY_VERSION = 1

#: Image normalization is likewise versioned: if we change how ffmpeg canonicalizes
#: Sample images, previously cached Runs are no longer comparable to new ones.
IMAGE_NORMALIZATION_VERSION = 1

#: The default prompt template revision. Bumping it invalidates cached Runs.
PROMPT_TEMPLATE_VERSION = 1
