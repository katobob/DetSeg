"""VOC and COCO-style mAP metrics implemented from scratch with NumPy.

Both evaluators accept plain Python annotations, not COCO JSON objects:

* Detection: ``{"image_id", "category_id", "bbox", "score"}``.
* Ground truth: ``{"image_id", "category_id", "bbox"}`` plus optional
  ``iscrowd``/``ignore`` for COCO and ``difficult`` for VOC.

``bbox_format="xyxy"`` is the default (matching :mod:`metrics.boxes`);
pass ``bbox_format="xywh"`` for standard COCO ``[x, y, w, h]`` annotations.

VOC uses the all-point precision/recall area. COCO uses IoU thresholds
0.50:0.05:0.95, 101 recall thresholds, area ranges and maxDets. For COCO,
a ground-truth ``area`` field is honored (as COCO uses segmentation area for
bbox evaluation); otherwise bbox area is used. Detection area is always bbox
area. Crowd ground truths use ``intersection / detection_area`` as their IoU
and may absorb multiple detections. Image ids are taken from the union of GT
and detection annotations; detections on images without GT are false positives.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .boxes import box_iou

__all__ = [
    "COCO_AREA_RANGES",
    "COCO_IOU_THRESHOLDS",
    "COCO_MAX_DETS",
    "COCO_RECALL_THRESHOLDS",
    "COCOEvaluator",
    "coco_map",
    "voc_ap",
    "voc_map",
]

COCO_IOU_THRESHOLDS = tuple(float(v) for v in np.linspace(0.5, 0.95, 10))
COCO_RECALL_THRESHOLDS = tuple(float(v) for v in np.linspace(0.0, 1.0, 101))
COCO_MAX_DETS = (1, 10, 100)
COCO_AREA_RANGES = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}


@dataclass(frozen=True)
class _Detection:
    image_id: Any
    category_id: Any
    box: np.ndarray
    score: float
    area: float


@dataclass(frozen=True)
class _GroundTruth:
    image_id: Any
    category_id: Any
    box: np.ndarray
    area: float
    crowd: bool
    ignore: bool
    difficult: bool


@dataclass(frozen=True)
class _ImageEval:
    image_id: Any
    dt_scores: np.ndarray
    # Shapes below are (T, D); T is the number of IoU thresholds.
    dt_match: np.ndarray
    dt_ignore: np.ndarray
    gt_ignore: np.ndarray


def _sorted_unique(values: Iterable[Any]) -> list[Any]:
    unique = set(values)
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=lambda value: (type(value).__name__, repr(value)))


def _validate_bbox_format(bbox_format: str) -> str:
    if not isinstance(bbox_format, str):
        raise TypeError("bbox_format must be 'xyxy' or 'xywh'")
    normalized = bbox_format.lower()
    if normalized not in {"xyxy", "xywh"}:
        raise ValueError(f"bbox_format must be 'xyxy' or 'xywh', got {bbox_format!r}")
    return normalized


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _decode_bbox(
    ann: Mapping[str, Any],
    bbox_format: str,
    index: int,
    kind: str,
) -> tuple[np.ndarray, float]:
    if "bbox" not in ann:
        raise KeyError(f"{kind}[{index}] is missing 'bbox'")
    try:
        raw = np.asarray(ann["bbox"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{kind}[{index}].bbox must contain four numbers") from exc
    if raw.shape != (4,):
        raise ValueError(
            f"{kind}[{index}].bbox must have shape (4,), got {raw.shape}"
        )
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{kind}[{index}].bbox must be finite")

    if bbox_format == "xywh":
        x, y, w, h = (float(v) for v in raw)
        box = np.array([x, y, x + w, y + h], dtype=np.float64)
        bbox_area = max(w, 0.0) * max(h, 0.0)
    else:
        box = raw.copy()
        bbox_area = max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)
    return box, bbox_area


def _annotation_area(
    ann: Mapping[str, Any],
    bbox_area: float,
    name: str,
) -> float:
    if "area" not in ann or ann["area"] is None:
        return bbox_area
    area = _finite_float(ann["area"], name)
    if area < 0:
        raise ValueError(f"{name} must be non-negative, got {area}")
    return area


def _parse_detections(
    detections: Iterable[Mapping[str, Any]], bbox_format: str
) -> list[_Detection]:
    parsed = []
    for index, ann in enumerate(detections):
        if not isinstance(ann, Mapping):
            raise TypeError(f"detections[{index}] must be a mapping")
        for key in ("image_id", "category_id", "bbox", "score"):
            if key not in ann:
                raise KeyError(f"detections[{index}] is missing {key!r}")
        box, area = _decode_bbox(ann, bbox_format, index, "detections")
        parsed.append(
            _Detection(
                image_id=ann["image_id"],
                category_id=ann["category_id"],
                box=box,
                score=_finite_float(ann["score"], f"detections[{index}].score"),
                area=area,
            )
        )
    return parsed


def _parse_ground_truths(
    ground_truths: Iterable[Mapping[str, Any]], bbox_format: str
) -> list[_GroundTruth]:
    parsed = []
    for index, ann in enumerate(ground_truths):
        if not isinstance(ann, Mapping):
            raise TypeError(f"ground_truths[{index}] must be a mapping")
        for key in ("image_id", "category_id", "bbox"):
            if key not in ann:
                raise KeyError(f"ground_truths[{index}] is missing {key!r}")
        box, bbox_area = _decode_bbox(ann, bbox_format, index, "ground_truths")
        parsed.append(
            _GroundTruth(
                image_id=ann["image_id"],
                category_id=ann["category_id"],
                box=box,
                area=_annotation_area(
                    ann, bbox_area, f"ground_truths[{index}].area"
                ),
                crowd=bool(ann.get("iscrowd", False)),
                ignore=bool(ann.get("ignore", False)),
                difficult=bool(ann.get("difficult", False)),
            )
        )
    return parsed


def _validate_thresholds(
    values: Iterable[float] | None,
    name: str,
    default: Iterable[float],
) -> np.ndarray:
    source = default if values is None else values
    try:
        arr = np.asarray(list(source), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 1-D sequence of numbers") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(f"{name} values must be in [0, 1]")
    if np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr


def _normalize_area_ranges(
    area_ranges: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]]:
    source = COCO_AREA_RANGES if area_ranges is None else area_ranges
    if not isinstance(source, Mapping):
        raise TypeError("area_ranges must be a mapping from label to (min, max)")
    if "all" not in source:
        raise ValueError("area_ranges must contain the 'all' range")

    normalized: dict[str, tuple[float, float]] = {}
    for label, bounds in source.items():
        if not isinstance(label, str) or not label:
            raise ValueError("area range labels must be non-empty strings")
        try:
            low_raw, high_raw = bounds
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"area_ranges[{label!r}] must be a (min, max) pair"
            ) from exc
        low = _finite_float(low_raw, f"area_ranges[{label!r}].min")
        high = _finite_float(high_raw, f"area_ranges[{label!r}].max")
        if low < 0.0 or high < low:
            raise ValueError(
                f"area_ranges[{label!r}] must satisfy 0 <= min <= max"
            )
        normalized[label] = (low, high)
    return normalized


def _normalize_max_dets(max_dets: Iterable[int] | int | None) -> tuple[int, ...]:
    if max_dets is None:
        return COCO_MAX_DETS
    if isinstance(max_dets, (int, np.integer)) and not isinstance(max_dets, bool):
        values = [int(max_dets)]
    else:
        try:
            values = list(max_dets)
        except TypeError as exc:
            raise TypeError("max_dets must be an int or an iterable of ints") from exc

    normalized = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"max_dets must contain positive ints, got {value!r}")
        if int(value) <= 0:
            raise ValueError(f"max_dets must contain positive ints, got {value!r}")
        normalized.append(int(value))
    if not normalized:
        raise ValueError("max_dets must not be empty")
    return tuple(sorted(set(normalized)))


def _box_areas(boxes: np.ndarray) -> np.ndarray:
    return np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
        boxes[:, 3] - boxes[:, 1], 0.0
    )


def _coco_iou(
    dt_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    dt_areas: np.ndarray,
    gt_crowd: np.ndarray,
) -> np.ndarray:
    """IoU matrix with COCO's crowd-corrected IoU for crowd GT columns."""
    n_dt, n_gt = len(dt_boxes), len(gt_boxes)
    if n_dt == 0 or n_gt == 0:
        return np.zeros((n_dt, n_gt), dtype=np.float64)

    ious = box_iou(dt_boxes, gt_boxes)
    crowd_indices = np.flatnonzero(gt_crowd)
    if crowd_indices.size:
        crowd_boxes = gt_boxes[crowd_indices]
        inter_w = np.maximum(
            np.minimum(dt_boxes[:, None, 2], crowd_boxes[None, :, 2])
            - np.maximum(dt_boxes[:, None, 0], crowd_boxes[None, :, 0]),
            0.0,
        )
        inter_h = np.maximum(
            np.minimum(dt_boxes[:, None, 3], crowd_boxes[None, :, 3])
            - np.maximum(dt_boxes[:, None, 1], crowd_boxes[None, :, 1]),
            0.0,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ious[:, crowd_indices] = (
                inter_w * inter_h / dt_areas[:, None]
            )
    return ious


def _match_image(
    ious: np.ndarray,
    gt_ignore: np.ndarray,
    gt_crowd: np.ndarray,
    dt_outside_area: np.ndarray,
    iou_thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy matching for one image, category and area range.

    Returns ``(dt_match, dt_ignore)``, both of shape ``(T, D)``. GT columns are
    already sorted so non-ignored GT boxes come before ignored/crowd boxes.
    """
    n_thresholds = len(iou_thresholds)
    n_dt, n_gt = ious.shape
    dt_match = np.zeros((n_thresholds, n_dt), dtype=bool)
    dt_ignore = np.zeros((n_thresholds, n_dt), dtype=bool)

    if n_dt == 0:
        return dt_match, dt_ignore

    if n_gt:
        for t_index, threshold in enumerate(iou_thresholds):
            matched_gt = np.zeros(n_gt, dtype=bool)
            # COCO uses a slightly smaller threshold when testing IoU == 1.
            effective_threshold = min(float(threshold), 1.0 - 1e-10)
            for d_index in range(n_dt):
                available = (~matched_gt) | gt_crowd
                valid = available & (ious[d_index] >= effective_threshold)
                if not valid.any():
                    continue

                # Prefer a non-ignored GT whenever one matches. This reproduces
                # COCO's "break on ignored GT after a real match" ordering.
                non_ignored = valid & ~gt_ignore
                if non_ignored.any():
                    valid = non_ignored

                # On equal IoU, COCO continues scanning and keeps the later GT.
                candidates = np.where(valid, ious[d_index], -np.inf)
                best_value = candidates.max()
                best_gt = int(np.flatnonzero(candidates == best_value)[-1])
                matched_gt[best_gt] = True
                dt_match[t_index, d_index] = True
                dt_ignore[t_index, d_index] = gt_ignore[best_gt]

    # Unmatched detections whose own area is outside this range are ignored.
    if np.any(dt_outside_area):
        dt_ignore |= (~dt_match) & dt_outside_area[None, :]
    return dt_match, dt_ignore


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute all-point interpolated VOC AP (VOC2010+ style).

    ``recall`` must be nondecreasing. The precision envelope is made
    monotonically nonincreasing before integrating over the recall jumps; no
    11-point sampling is used.
    """
    rec = np.asarray(recall, dtype=np.float64)
    prec = np.asarray(precision, dtype=np.float64)
    if rec.ndim != 1 or prec.ndim != 1 or rec.shape != prec.shape:
        raise ValueError("recall and precision must be 1-D arrays of equal length")
    if not (np.all(np.isfinite(rec)) and np.all(np.isfinite(prec))):
        raise ValueError("recall and precision must be finite")
    if rec.size == 0:
        return 0.0
    if np.any(np.diff(rec) < 0):
        raise ValueError("recall must be nondecreasing")

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    # Precision envelope: at each recall, keep the best precision at or above it.
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    step = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[step + 1] - mrec[step]) * mpre[step + 1]))


def voc_map(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    iou_threshold: float = 0.5,
    max_dets: int | None = None,
    bbox_format: str = "xyxy",
) -> dict[str, Any]:
    """Compute per-class VOC AP and mAP with all-point interpolation.

    Args:
        detections: Detection mappings.
        ground_truths: Ground-truth mappings. ``difficult``, ``ignore`` and
            ``iscrowd`` ground truths are ignored.
        iou_threshold: Matching threshold (VOC default 0.5).
        max_dets: Optional per-image, per-class detection cap.
        bbox_format: ``"xyxy"`` (default) or ``"xywh"``.

    Returns:
        ``{"mAP", "ap_per_class", "precision", "recall", "n_pos"}``. The curve
        dicts contain raw per-detection curves keyed by category id. Categories
        with no non-ignored GT get AP 0.0; an entirely empty GT set gives mAP 0.
    """
    bbox_format = _validate_bbox_format(bbox_format)
    threshold = _finite_float(iou_threshold, "iou_threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    if max_dets is not None:
        if isinstance(max_dets, bool) or not isinstance(max_dets, (int, np.integer)):
            raise ValueError("max_dets must be a positive integer or None")
        if int(max_dets) <= 0:
            raise ValueError("max_dets must be positive")
        max_dets = int(max_dets)

    parsed_dts = _parse_detections(detections, bbox_format)
    parsed_gts = _parse_ground_truths(ground_truths, bbox_format)
    category_ids = _sorted_unique(gt.category_id for gt in parsed_gts)

    gt_by_category: dict[Any, dict[Any, list[_GroundTruth]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for gt in parsed_gts:
        gt_by_category[gt.category_id][gt.image_id].append(gt)
    dts_by_category: dict[Any, list[_Detection]] = defaultdict(list)
    for det in parsed_dts:
        dts_by_category[det.category_id].append(det)

    ap_per_class: dict[Any, float] = {}
    precision_by_class: dict[Any, np.ndarray] = {}
    recall_by_class: dict[Any, np.ndarray] = {}
    n_pos_by_class: dict[Any, int] = {}

    for category_id in category_ids:
        image_data: dict[Any, dict[str, Any]] = {}
        for image_id, gts in gt_by_category.get(category_id, {}).items():
            image_data[image_id] = {
                "boxes": np.stack([gt.box for gt in gts]),
                "ignored": np.array(
                    [gt.difficult or gt.ignore or gt.crowd for gt in gts],
                    dtype=bool,
                ),
                "matched": np.zeros(len(gts), dtype=bool),
            }

        n_pos = sum(
            int(np.count_nonzero(~data["ignored"])) for data in image_data.values()
        )
        n_pos_by_class[category_id] = n_pos

        detections_for_class = sorted(
            dts_by_category.get(category_id, []), key=lambda det: -det.score
        )
        seen_per_image: dict[Any, int] = {}
        true_positive: list[int] = []
        false_positive: list[int] = []

        for det in detections_for_class:
            if max_dets is not None:
                seen = seen_per_image.get(det.image_id, 0)
                if seen >= max_dets:
                    continue
                seen_per_image[det.image_id] = seen + 1

            data = image_data.get(det.image_id)
            if data is None:
                true_positive.append(0)
                false_positive.append(1)
                continue

            ious = box_iou(det.box[None, :], data["boxes"])[0]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] < threshold:
                true_positive.append(0)
                false_positive.append(1)
            elif data["ignored"][best_gt]:
                # Matching a difficult/crowd GT is neither a TP nor an FP.
                continue
            elif not data["matched"][best_gt]:
                data["matched"][best_gt] = True
                true_positive.append(1)
                false_positive.append(0)
            else:
                true_positive.append(0)
                false_positive.append(1)

        if n_pos == 0 or not true_positive:
            ap = 0.0
            recall = np.empty((0,), dtype=np.float64)
            precision = np.empty((0,), dtype=np.float64)
        else:
            tp_cum = np.cumsum(np.asarray(true_positive, dtype=np.float64))
            fp_cum = np.cumsum(np.asarray(false_positive, dtype=np.float64))
            recall = tp_cum / n_pos
            precision = tp_cum / (tp_cum + fp_cum)
            ap = voc_ap(recall, precision)

        ap_per_class[category_id] = ap
        precision_by_class[category_id] = precision
        recall_by_class[category_id] = recall

    map_value = (
        float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    )
    return {
        "mAP": map_value,
        "ap_per_class": ap_per_class,
        "precision": precision_by_class,
        "recall": recall_by_class,
        "n_pos": n_pos_by_class,
    }


class COCOEvaluator:
    """COCO-style bbox evaluator with area ranges, maxDets and 101-point AP.

    Typical usage::

        evaluator = COCOEvaluator(detections, ground_truths)
        metrics = evaluator.evaluate().accumulate().summarize()

    ``evaluate`` performs per-image matching, ``accumulate`` builds the
    precision/recall tensors, and ``summarize`` returns COCO's standard metrics.
    ``precision`` has shape ``(T, R, K, A, M)`` and ``recall`` has shape
    ``(T, K, A, M)``; entries for categories/areas without positive GT are -1.
    """

    def __init__(
        self,
        detections: Iterable[Mapping[str, Any]],
        ground_truths: Iterable[Mapping[str, Any]],
        iou_thresholds: Iterable[float] | None = None,
        recall_thresholds: Iterable[float] | None = None,
        area_ranges: Mapping[str, tuple[float, float]] | None = None,
        max_dets: Iterable[int] | int | None = None,
        bbox_format: str = "xyxy",
    ) -> None:
        self.bbox_format = _validate_bbox_format(bbox_format)
        self.iou_thresholds = _validate_thresholds(
            iou_thresholds, "iou_thresholds", COCO_IOU_THRESHOLDS
        )
        self.recall_thresholds = _validate_thresholds(
            recall_thresholds, "recall_thresholds", COCO_RECALL_THRESHOLDS
        )
        self.area_ranges = _normalize_area_ranges(area_ranges)
        self.max_dets = _normalize_max_dets(max_dets)

        self.detections = _parse_detections(detections, self.bbox_format)
        self.ground_truths = _parse_ground_truths(
            ground_truths, self.bbox_format
        )
        self.category_ids = _sorted_unique(
            gt.category_id for gt in self.ground_truths
        )
        self.image_ids = _sorted_unique(
            [item.image_id for item in self.detections]
            + [item.image_id for item in self.ground_truths]
        )

        self._gts: dict[tuple[Any, Any], list[_GroundTruth]] = defaultdict(list)
        self._dts: dict[tuple[Any, Any], list[_Detection]] = defaultdict(list)
        for gt in self.ground_truths:
            self._gts[(gt.image_id, gt.category_id)].append(gt)
        for det in self.detections:
            self._dts[(det.image_id, det.category_id)].append(det)

        self._eval_entries: dict[tuple[Any, int], list[_ImageEval]] = {}
        self._evaluated = False
        self.precision: np.ndarray | None = None
        self.recall: np.ndarray | None = None
        self.stats: dict[str, float] | None = None

    def evaluate(self) -> "COCOEvaluator":
        """Run per-image, per-category matching for every area range."""
        entries: dict[tuple[Any, int], list[_ImageEval]] = {}
        max_det_limit = self.max_dets[-1]

        for category_id in self.category_ids:
            for image_id in self.image_ids:
                gts = self._gts.get((image_id, category_id))
                dts = self._dts.get((image_id, category_id))
                if not gts and not dts:
                    continue

                sorted_dts = sorted(
                    dts or (), key=lambda det: -det.score
                )[:max_det_limit]
                dt_boxes = (
                    np.stack([det.box for det in sorted_dts])
                    if sorted_dts
                    else np.empty((0, 4), dtype=np.float64)
                )
                dt_scores = np.asarray(
                    [det.score for det in sorted_dts], dtype=np.float64
                )
                dt_areas = np.asarray(
                    [det.area for det in sorted_dts], dtype=np.float64
                )

                gt_list = gts or []
                gt_boxes = (
                    np.stack([gt.box for gt in gt_list])
                    if gt_list
                    else np.empty((0, 4), dtype=np.float64)
                )
                gt_areas = np.asarray(
                    [gt.area for gt in gt_list], dtype=np.float64
                )
                gt_crowd = np.asarray(
                    [gt.crowd for gt in gt_list], dtype=bool
                )
                gt_ignore_base = np.asarray(
                    [gt.ignore or gt.crowd for gt in gt_list], dtype=bool
                )
                ious = _coco_iou(dt_boxes, gt_boxes, dt_areas, gt_crowd)

                for area_index, (low, high) in enumerate(
                    self.area_ranges.values()
                ):
                    gt_ignore = gt_ignore_base | (gt_areas < low) | (gt_areas > high)
                    gt_order = np.argsort(gt_ignore, kind="stable")
                    sorted_ignore = gt_ignore[gt_order]
                    sorted_crowd = gt_crowd[gt_order]
                    sorted_ious = ious[:, gt_order]

                    dt_outside = (dt_areas < low) | (dt_areas > high)
                    dt_match, dt_ignore = _match_image(
                        sorted_ious,
                        sorted_ignore,
                        sorted_crowd,
                        dt_outside,
                        self.iou_thresholds,
                    )
                    entries.setdefault((category_id, area_index), []).append(
                        _ImageEval(
                            image_id=image_id,
                            dt_scores=dt_scores,
                            dt_match=dt_match,
                            dt_ignore=dt_ignore,
                            gt_ignore=sorted_ignore,
                        )
                    )

        self._eval_entries = entries
        self._evaluated = True
        self.precision = None
        self.recall = None
        self.stats = None
        return self

    def accumulate(self) -> "COCOEvaluator":
        """Accumulate per-image matches into COCO precision/recall tensors."""
        if not self._evaluated:
            raise RuntimeError("evaluate() must be called before accumulate()")

        n_iou = len(self.iou_thresholds)
        n_recall = len(self.recall_thresholds)
        n_category = len(self.category_ids)
        n_area = len(self.area_ranges)
        n_max_det = len(self.max_dets)

        precision = np.full(
            (n_iou, n_recall, n_category, n_area, n_max_det),
            -1.0,
            dtype=np.float64,
        )
        recall = np.full(
            (n_iou, n_category, n_area, n_max_det),
            -1.0,
            dtype=np.float64,
        )

        for category_index, category_id in enumerate(self.category_ids):
            for area_index in range(n_area):
                entries = self._eval_entries.get((category_id, area_index), [])
                if not entries:
                    continue

                n_positive_gt = sum(
                    int(np.count_nonzero(~entry.gt_ignore)) for entry in entries
                )
                if n_positive_gt == 0:
                    continue

                for max_det_index, max_det in enumerate(self.max_dets):
                    dt_scores = np.concatenate(
                        [entry.dt_scores[:max_det] for entry in entries]
                    )
                    dt_match = np.concatenate(
                        [
                            entry.dt_match[:, :max_det]
                            for entry in entries
                        ],
                        axis=1,
                    )
                    dt_ignore = np.concatenate(
                        [
                            entry.dt_ignore[:, :max_det]
                            for entry in entries
                        ],
                        axis=1,
                    )

                    order = np.argsort(-dt_scores, kind="stable")
                    dt_scores = dt_scores[order]
                    dt_match = dt_match[:, order]
                    dt_ignore = dt_ignore[:, order]
                    n_detections = len(dt_scores)

                    for iou_index in range(n_iou):
                        tp = dt_match[iou_index] & ~dt_ignore[iou_index]
                        fp = ~dt_match[iou_index] & ~dt_ignore[iou_index]
                        tp_sum = np.cumsum(tp, dtype=np.float64)
                        fp_sum = np.cumsum(fp, dtype=np.float64)

                        if n_detections == 0:
                            sampled_precision = np.zeros(
                                n_recall, dtype=np.float64
                            )
                            recall[
                                iou_index,
                                category_index,
                                area_index,
                                max_det_index,
                            ] = 0.0
                            precision[
                                iou_index,
                                :,
                                category_index,
                                area_index,
                                max_det_index,
                            ] = sampled_precision
                            continue

                        rc = tp_sum / n_positive_gt
                        pr = tp_sum / (tp_sum + fp_sum + np.spacing(1))
                        # Envelope: at recall r, use the best precision at
                        # recall >= r, as COCO's 101-point interpolation does.
                        pr = np.maximum.accumulate(pr[::-1])[::-1]

                        sampled_precision = np.zeros(
                            n_recall, dtype=np.float64
                        )
                        indices = np.searchsorted(
                            rc, self.recall_thresholds, side="left"
                        )
                        valid = indices < n_detections
                        sampled_precision[valid] = pr[indices[valid]]

                        recall[
                            iou_index, category_index, area_index, max_det_index
                        ] = rc[-1]
                        precision[
                            iou_index,
                            :,
                            category_index,
                            area_index,
                            max_det_index,
                        ] = sampled_precision

        self.precision = precision
        self.recall = recall
        return self

    @staticmethod
    def _mean_valid(values: np.ndarray) -> float:
        valid = values[values > -1.0]
        return float(np.mean(valid)) if valid.size else -1.0

    def _mean_precision(
        self,
        area_label: str,
        max_det: int,
        iou_threshold: float | None = None,
    ) -> float:
        if self.precision is None:
            raise RuntimeError("accumulate() must be called before summarize()")
        area_index = list(self.area_ranges).index(area_label)
        max_det_index = self.max_dets.index(max_det)
        if iou_threshold is None:
            values = self.precision[:, :, :, area_index, max_det_index]
        else:
            threshold_index = self._iou_index(iou_threshold)
            if threshold_index is None:
                return -1.0
            values = self.precision[
                threshold_index, :, :, area_index, max_det_index
            ]
        return self._mean_valid(values)

    def _mean_recall(self, area_label: str, max_det: int) -> float:
        if self.recall is None:
            raise RuntimeError("accumulate() must be called before summarize()")
        area_index = list(self.area_ranges).index(area_label)
        max_det_index = self.max_dets.index(max_det)
        return self._mean_valid(self.recall[:, :, area_index, max_det_index])

    def _iou_index(self, threshold: float) -> int | None:
        matches = np.flatnonzero(
            np.isclose(self.iou_thresholds, threshold, rtol=0.0, atol=1e-8)
        )
        return int(matches[0]) if matches.size else None

    def summarize(self) -> dict[str, float]:
        """Return COCO's standard AP/AR metrics as a dictionary.

        ``AP`` averages all requested IoU and recall thresholds over all
        categories for the ``all`` area range and the largest maxDets. ``AP50``
        and ``AP75`` are included when those thresholds exist. ``AR<m>`` is
        computed for each maxDets value, and ``ARs``/``ARm``/``ARl`` use the
        largest maxDets.
        """
        if self.precision is None or self.recall is None:
            raise RuntimeError("evaluate() and accumulate() must be called first")

        max_det = self.max_dets[-1]
        metrics: dict[str, float] = {
            "AP": self._mean_precision("all", max_det),
        }
        for name, threshold in (("AP50", 0.5), ("AP75", 0.75)):
            if self._iou_index(threshold) is not None:
                metrics[name] = self._mean_precision(
                    "all", max_det, iou_threshold=threshold
                )

        area_suffixes = {"small": "s", "medium": "m", "large": "l"}
        for area_label in self.area_ranges:
            if area_label == "all":
                continue
            suffix = area_suffixes.get(area_label, f"_{area_label}")
            metrics[f"AP{suffix}"] = self._mean_precision(area_label, max_det)

        for max_det_value in self.max_dets:
            metrics[f"AR{max_det_value}"] = self._mean_recall(
                "all", max_det_value
            )
        for area_label in self.area_ranges:
            if area_label == "all":
                continue
            suffix = area_suffixes.get(area_label, f"_{area_label}")
            metrics[f"AR{suffix}"] = self._mean_recall(area_label, max_det)

        self.stats = metrics
        return metrics


def coco_map(
    detections: Iterable[Mapping[str, Any]],
    ground_truths: Iterable[Mapping[str, Any]],
    iou_thresholds: Iterable[float] | None = None,
    recall_thresholds: Iterable[float] | None = None,
    area_ranges: Mapping[str, tuple[float, float]] | None = None,
    max_dets: Iterable[int] | int | None = None,
    bbox_format: str = "xyxy",
) -> dict[str, float]:
    """Convenience wrapper returning :class:`COCOEvaluator`'s summary dict."""
    evaluator = COCOEvaluator(
        detections,
        ground_truths,
        iou_thresholds=iou_thresholds,
        recall_thresholds=recall_thresholds,
        area_ranges=area_ranges,
        max_dets=max_dets,
        bbox_format=bbox_format,
    )
    evaluator.evaluate().accumulate()
    return evaluator.summarize()
