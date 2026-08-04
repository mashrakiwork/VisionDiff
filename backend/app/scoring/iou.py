"""Intersection over union for object grounding.

The metric for ``grounding_bbox``. IoU is the standard: the overlap of the
predicted and reference boxes divided by their union, so a box that is right but
twice the size is penalised as much as one that is offset.

The Score is the IoU itself rather than a thresholded 0/1, because "nearly on the
object" and "on the wrong side of the image" are genuinely different and the
confidence interval can use the difference. The pass threshold is the
conventional IoU@0.5, so the Regression Matrix still says what the literature
means by a detection.

Boxes are ``[x0, y0, x1, y1]`` normalised to 0-1, which is what the Sample schema
enforces for Ground Truth. Resolution independence matters here: the Scorer never
sees the image, and a pixel box would be uninterpretable without its dimensions.
"""

from __future__ import annotations

from typing import ClassVar

from app.core.glossary import TaskType
from app.scoring.base import Scorer, ScoreResult, ScoringInput
from app.scoring.extract import extract_bbox

#: The conventional detection threshold.
IOU_THRESHOLD = 0.5


class IouScorer(Scorer):
    """Continuous IoU, passing at 0.5."""

    name: ClassVar[str] = "iou"
    version: ClassVar[int] = 1
    task_types: ClassVar[tuple[TaskType, ...]] = (TaskType.GROUNDING_BBOX,)
    pass_threshold: ClassVar[float] = IOU_THRESHOLD

    def _score(self, item: ScoringInput) -> ScoreResult:
        expected = item.ground_truth if isinstance(item.ground_truth, list) else None
        if expected is None or len(expected) != 4:
            return self.result(0.0, detail={"reason": "ground truth is not a bounding box"})

        predicted = extract_bbox(item.raw_output)
        if predicted is None:
            return self.result(
                0.0,
                detail={"reason": "no bounding box in output", "expected": expected},
            )

        overlap = intersection_over_union(predicted, [float(value) for value in expected])
        return self.result(
            overlap,
            parsed=predicted,
            detail={
                "expected": expected,
                "iou": round(overlap, 4),
                "threshold": IOU_THRESHOLD,
            },
        )


def intersection_over_union(left: list[float], right: list[float]) -> float:
    """IoU of two ``[x0, y0, x1, y1]`` boxes. Zero when they do not overlap."""
    left_x0, left_y0, left_x1, left_y1 = _ordered(left)
    right_x0, right_y0, right_x1, right_y1 = _ordered(right)

    inner_width = min(left_x1, right_x1) - max(left_x0, right_x0)
    inner_height = min(left_y1, right_y1) - max(left_y0, right_y0)
    if inner_width <= 0 or inner_height <= 0:
        return 0.0

    intersection = inner_width * inner_height
    union = (
        (left_x1 - left_x0) * (left_y1 - left_y0)
        + (right_x1 - right_x0) * (right_y1 - right_y0)
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _ordered(box: list[float]) -> tuple[float, float, float, float]:
    """Sort the corners.

    A Model that emitted its box bottom-right first has still located the object.
    Ground Truth is validated as ordered at import, so this only ever rescues a
    prediction.
    """
    x0, y0, x1, y1 = (float(value) for value in box)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
