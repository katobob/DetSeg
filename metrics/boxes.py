"""Bounding-box utilities implemented with NumPy.

All boxes are expected in ``(x1, y1, x2, y2)`` format. The vectorized
``box_iou``, ``nms`` and ``batched_nms`` follow ``torchvision.ops`` semantics
(strictly suppress when IoU > threshold, stable descending score order), while
``soft_nms`` implements the Soft-NMS rescoring rules. ``nms_naive`` is kept as
an intentionally slow, scalar-Python reference for benchmarking only.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "batched_nms",
    "box_iou",
    "nms",
    "nms_naive",
    "soft_nms",
]


def _as_boxes(boxes: np.ndarray, name: str) -> np.ndarray:
    """Validate an ``(N, 4)`` box array and promote integers to float64."""
    arr = np.asarray(boxes)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"{name} must have shape (N, 4), got {arr.shape}")
    if not (
        np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"{name} must contain real numbers, got dtype {arr.dtype}")
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


def _as_scores(scores: np.ndarray, n: int) -> np.ndarray:
    """Validate a length-``n`` score vector and return it as float64."""
    arr = np.asarray(scores)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"scores must have shape ({n},), got {arr.shape}")
    if not (
        np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"scores must contain real numbers, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _descending_order(scores: np.ndarray) -> np.ndarray:
    """Stable descending argsort, placing NaNs first like torch's argsort."""
    nan_mask = np.isnan(scores)
    if not np.any(nan_mask):
        return np.argsort(-scores, kind="stable")

    finite = np.flatnonzero(~nan_mask)
    ordered_finite = finite[np.argsort(-scores[finite], kind="stable")]
    return np.concatenate((np.flatnonzero(nan_mask), ordered_finite))


def box_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of boxes.

    Args:
        boxes1: Array of shape ``(N, 4)``.
        boxes2: Array of shape ``(M, 4)``.

    Returns:
        Array of shape ``(N, M)``. It is computed with NumPy broadcasting, so
        there is no N-by-M Python loop. Coordinates are clamped identically to
        ``torchvision.ops.box_iou``; two zero-area boxes therefore produce NaN
        where both areas (and thus the union) are zero.
    """
    b1 = _as_boxes(boxes1, "boxes1")
    b2 = _as_boxes(boxes2, "boxes2")

    area1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(
        b1[:, 3] - b1[:, 1], 0.0
    )
    area2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(
        b2[:, 3] - b2[:, 1], 0.0
    )

    inter_w = np.maximum(
        np.minimum(b1[:, None, 2], b2[None, :, 2])
        - np.maximum(b1[:, None, 0], b2[None, :, 0]),
        0.0,
    )
    inter_h = np.maximum(
        np.minimum(b1[:, None, 3], b2[None, :, 3])
        - np.maximum(b1[:, None, 1], b2[None, :, 1]),
        0.0,
    )
    inter = inter_w * inter_h
    union = area1[:, None] + area2[None, :] - inter

    # Match torchvision: 0/0 is NaN, and NMS treats NaN as "not > threshold".
    with np.errstate(divide="ignore", invalid="ignore"):
        return inter / union


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression, returning kept indices.

    Boxes are visited in stable descending score order. A remaining box is
    suppressed only when its IoU with the current best box is strictly greater
    than ``iou_threshold``; the returned indices are sorted by decreasing score.
    """
    boxes_arr = _as_boxes(boxes, "boxes")
    scores_arr = _as_scores(scores, len(boxes_arr))
    n = len(boxes_arr)
    if n == 0:
        return np.empty((0,), dtype=np.int64)

    order = _descending_order(scores_arr)
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break

        rest = order[1:]
        ious = box_iou(boxes_arr[best : best + 1], boxes_arr[rest])[0]
        # Use ~(iou > threshold), not iou <= threshold, so NaN IoUs are kept
        # just as they are by torchvision's NMS.
        order = rest[~(ious > iou_threshold)]

    return np.asarray(keep, dtype=np.int64)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.3,
    sigma: float = 0.5,
    method: str = "gaussian",
    score_threshold: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-NMS with linear or Gaussian score decay.

    At every iteration the highest-scoring remaining box is kept, then:

    * ``method="gaussian"``: every remaining box is multiplied by
      ``exp(-iou**2 / sigma)``.
    * ``method="linear"``: boxes with ``iou >= iou_threshold`` are multiplied
      by ``1 - iou``; other boxes keep their score.

    Boxes whose score drops to ``score_threshold`` or below are discarded. As a
    result, ``iou_threshold`` is only used by the linear variant, matching the
    standard Soft-NMS formulation.

    Returns:
        ``(keep, kept_scores)`` where ``keep`` contains original box indices in
        final decreasing-score order and ``kept_scores`` contains their decayed
        scores (float64). The input arrays are not modified.
    """
    boxes_arr = _as_boxes(boxes, "boxes")
    scores_arr = _as_scores(scores, len(boxes_arr)).copy()
    method = method.lower()
    if method not in {"linear", "gaussian"}:
        raise ValueError("method must be 'linear' or 'gaussian'")
    if method == "gaussian" and sigma <= 0:
        raise ValueError("sigma must be positive for method='gaussian'")

    n = len(boxes_arr)
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)

    remaining = np.ones(n, dtype=bool)
    keep: list[int] = []
    kept_scores: list[float] = []

    while True:
        active = np.flatnonzero(remaining)
        if active.size == 0:
            break

        # np.argmax picks the first maximum, so score ties keep the lower index.
        best = int(active[np.argmax(scores_arr[active])])
        best_score = scores_arr[best]
        if best_score <= score_threshold:
            break

        keep.append(best)
        kept_scores.append(float(best_score))
        remaining[best] = False

        others = np.flatnonzero(remaining)
        if others.size == 0:
            break

        ious = box_iou(boxes_arr[best : best + 1], boxes_arr[others])[0]
        if method == "gaussian":
            weights = np.exp(-(ious * ious) / sigma)
        else:
            weights = np.ones_like(ious)
            decay_mask = ious >= iou_threshold
            weights[decay_mask] = 1.0 - ious[decay_mask]

        scores_arr[others] *= weights
        remaining[others[scores_arr[others] <= score_threshold]] = False

    return np.asarray(keep, dtype=np.int64), np.asarray(kept_scores, dtype=np.float64)


def batched_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    idxs: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Class-aware NMS using the per-class coordinate-offset trick.

    Boxes are shifted by ``class_id * (max_coordinate + 1)`` before a single
    global NMS call, so boxes from different classes no longer overlap. This
    mirrors ``torchvision.ops.batched_nms``. Boxes are expected to be
    non-negative ``(x1, y1, x2, y2)`` coordinates, as in torchvision.
    """
    boxes_arr = _as_boxes(boxes, "boxes")
    scores_arr = _as_scores(scores, len(boxes_arr))
    idxs_arr = np.asarray(idxs)
    if idxs_arr.ndim != 1 or idxs_arr.shape[0] != len(boxes_arr):
        raise ValueError(
            f"idxs must have shape ({len(boxes_arr)},), got {idxs_arr.shape}"
        )
    if not (
        np.issubdtype(idxs_arr.dtype, np.floating)
        or np.issubdtype(idxs_arr.dtype, np.integer)
    ):
        raise TypeError(f"idxs must contain real numbers, got dtype {idxs_arr.dtype}")

    if len(boxes_arr) == 0:
        return np.empty((0,), dtype=np.int64)

    # Keep the arithmetic in the boxes' dtype to follow torchvision closely.
    max_coordinate = boxes_arr.max()
    offset_scale = max_coordinate + boxes_arr.dtype.type(1)
    offsets = idxs_arr.astype(boxes_arr.dtype, copy=False) * offset_scale
    boxes_for_nms = boxes_arr + offsets[:, None]
    return nms(boxes_for_nms, scores_arr, iou_threshold)


def nms_naive(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> np.ndarray:
    """Scalar-Python NMS reference, used only to measure vectorization gains.

    Semantics match :func:`nms`, but every IoU is computed inside a nested
    Python loop instead of with NumPy broadcasting.
    """
    boxes_arr = _as_boxes(boxes, "boxes")
    scores_arr = _as_scores(scores, len(boxes_arr))
    n = len(boxes_arr)
    if n == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes_arr[:, 0].tolist()
    y1 = boxes_arr[:, 1].tolist()
    x2 = boxes_arr[:, 2].tolist()
    y2 = boxes_arr[:, 3].tolist()
    areas = [
        max(x2[i] - x1[i], 0.0) * max(y2[i] - y1[i], 0.0) for i in range(n)
    ]

    order = _descending_order(scores_arr).tolist()
    keep: list[int] = []

    while order:
        best = order[0]
        keep.append(best)
        if len(order) == 1:
            break

        bx1, by1, bx2, by2 = x1[best], y1[best], x2[best], y2[best]
        best_area = areas[best]
        rest: list[int] = []

        for other in order[1:]:
            inter_w = min(bx2, x2[other]) - max(bx1, x1[other])
            inter_h = min(by2, y2[other]) - max(by1, y1[other])
            inter = (
                inter_w * inter_h if inter_w > 0.0 and inter_h > 0.0 else 0.0
            )
            union = best_area + areas[other] - inter
            iou = inter / union if union > 0.0 else float("nan")
            if not (iou > iou_threshold):
                rest.append(other)

        order = rest

    return np.asarray(keep, dtype=np.int64)
