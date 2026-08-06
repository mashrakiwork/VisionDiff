"""Typed application errors and their HTTP mapping.

Every failure the user can plausibly hit gets a specific class with an actionable
message. The UI renders ``remedy`` verbatim, so a missing LM Studio produces a
setup card rather than a stack trace.
"""

from __future__ import annotations

from fastapi import status


class VisionDiffError(Exception):
    """Base class for all expected VisionDiff failures."""

    http_status: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str, *, remedy: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy

    def to_payload(self) -> dict[str, str | None]:
        return {"code": self.code, "message": self.message, "remedy": self.remedy}


class LMStudioUnavailableError(VisionDiffError):
    """The LM Studio server could not be reached and could not be started."""

    http_status = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "lmstudio_unavailable"


class LMStudioApiError(VisionDiffError):
    """LM Studio responded, but with an error."""

    http_status = status.HTTP_502_BAD_GATEWAY
    code = "lmstudio_api_error"


class ModelNotFoundError(VisionDiffError):
    http_status = status.HTTP_404_NOT_FOUND
    code = "model_not_found"


class ModelNotVisionCapableError(VisionDiffError):
    """A Model was selected for a Comparison but cannot accept images.

    Guarded at selection time rather than at inference time, because discovering
    this halfway through a Run wastes minutes of GPU time.
    """

    http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "model_not_vision_capable"


class InsufficientResourcesError(VisionDiffError):
    """The Fit Estimator returned RED for a requested Model."""

    http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "insufficient_resources"


class ConfirmationRequiredError(VisionDiffError):
    """A destructive action was requested without explicit confirmation.

    Distinct from a generic failure so the UI can open its confirmation dialog
    rather than showing an error.
    """

    http_status = status.HTTP_400_BAD_REQUEST
    code = "confirmation_required"


class ModelNotDeletableError(VisionDiffError):
    """The Model exists but VisionDiff must not remove it.

    Chiefly models bundled with LM Studio itself, which live outside the user's
    download directories and would break the installation if removed.
    """

    http_status = status.HTTP_409_CONFLICT
    code = "model_not_deletable"


class InsufficientDiskError(VisionDiffError):
    """Not enough free disk to complete a download."""

    http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "insufficient_disk"


class DatasetNotFoundError(VisionDiffError):
    http_status = status.HTTP_404_NOT_FOUND
    code = "dataset_not_found"


class DatasetInvalidError(VisionDiffError):
    """An imported Dataset failed schema or checksum validation."""

    http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "dataset_invalid"


class DatasetNotEditableError(VisionDiffError):
    """The Dataset exists but must not be changed or removed.

    Two reasons, and the message says which. A built-in is generated from a seed
    and is the same on every machine, which is what makes a Run over it
    comparable with someone else's; editing one in place would quietly break
    that, and deleting one is undone by re-running the generator anyway.

    A Dataset something has already measured is the other. Its identity is inside
    the Fingerprint of every Run over it, so changing it would leave stored Runs
    describing a Dataset that no longer exists — the precise failure the content
    hash is there to prevent.
    """

    http_status = status.HTTP_409_CONFLICT
    code = "dataset_not_editable"


class PathNotBrowsableError(VisionDiffError):
    """A directory the folder picker cannot list.

    Missing, not a directory, or refused by the operating system. One class for
    all three because the caller does the same thing with each — say so and stay
    where it was — and because distinguishing "does not exist" from "you may not
    look" is a distinction the filesystem itself declines to make reliably.
    """

    http_status = status.HTTP_400_BAD_REQUEST
    code = "path_not_browsable"


class InferenceTimeoutError(VisionDiffError):
    """One Sample's request did not return inside the per-Sample ceiling.

    Recorded on that Prediction and scored zero, like any other inference
    failure — the Run carries on. It exists as its own class because the ceiling
    is a deadlock guard rather than a performance limit: without it a request
    that never returns holds the process-wide lock, and every later Run with it.
    """

    http_status = status.HTTP_504_GATEWAY_TIMEOUT
    code = "inference_timeout"


class RunNotFoundError(VisionDiffError):
    http_status = status.HTTP_404_NOT_FOUND
    code = "run_not_found"


class ComparisonNotFoundError(VisionDiffError):
    http_status = status.HTTP_404_NOT_FOUND
    code = "comparison_not_found"


class RunNotComparableError(VisionDiffError):
    """An existing Run was selected for a Comparison but cannot serve as a side.

    Reusing earlier work is the point — a finished Run is a real measurement and
    re-running it costs minutes of GPU for an answer already on disk — but only
    where the pairing is meaningful: both sides must be finished and over the
    same Dataset, and a Run cannot be compared against itself.
    """

    http_status = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "run_not_comparable"


class ReportNotAvailableError(VisionDiffError):
    """A Report was requested for a Comparison that has no Verdict to report.

    A Report leads with a Verdict and its confidence interval. A Comparison that
    failed or was cancelled has neither — one of its Runs stopped part-way — and
    exporting a file headed ``NO CHANGE`` over a Dataset nobody finished would be
    a confident claim about a measurement that was never taken.
    """

    http_status = status.HTTP_409_CONFLICT
    code = "report_not_available"


class RunnerBusyError(VisionDiffError):
    """Another Comparison holds the sequential execution lock.

    VisionDiff deliberately refuses to run two Models concurrently: doing so would
    contend for VRAM and make every latency measurement meaningless.
    """

    http_status = status.HTTP_409_CONFLICT
    code = "runner_busy"


class ToolMissingError(VisionDiffError):
    """A required external tool (ffmpeg, the lms CLI) is not installed."""

    http_status = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "tool_missing"
