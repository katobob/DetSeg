import numpy as np
import pytest

from metrics.map import COCOEvaluator, coco_map, voc_ap, voc_map


def _det(image_id, category_id, bbox, score):
    return {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "score": score,
    }


def _gt(image_id, category_id, bbox, **extra):
    ann = {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
    }
    ann.update(extra)
    return ann


def _to_xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def test_voc_ap_is_all_point_not_11_point():
    recall = np.array([0.25, 0.5, 0.75, 1.0])
    precision = np.array([1.0, 0.5, 0.75, 0.5])

    assert voc_ap(recall, precision) == pytest.approx(0.75)
    assert voc_ap(np.array([]), np.array([])) == 0.0


def test_voc_ap_validates_curves():
    with pytest.raises(ValueError, match="equal length"):
        voc_ap(np.array([0.5]), np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="nondecreasing"):
        voc_ap(np.array([0.6, 0.4]), np.array([1.0, 1.0]))


def test_voc_map_perfect_predictions_and_xywh():
    gts = [
        _gt(1, 0, [0, 0, 10, 10]),
        _gt(1, 1, [20, 20, 30, 30]),
        _gt(2, 0, [50, 50, 60, 60]),
    ]
    dets = [
        _det(1, 0, [0, 0, 10, 10], 0.9),
        _det(1, 1, [20, 20, 30, 30], 0.8),
        _det(2, 0, [50, 50, 60, 60], 0.7),
    ]

    result = voc_map(dets, gts)
    assert result["mAP"] == pytest.approx(1.0)
    assert result["ap_per_class"] == {0: 1.0, 1: 1.0}
    assert result["n_pos"] == {0: 2, 1: 1}
    np.testing.assert_allclose(result["recall"][0], [0.5, 1.0])
    np.testing.assert_allclose(result["precision"][0], [1.0, 1.0])

    xywh_result = voc_map(
        [
            _det(1, 0, _to_xywh([0, 0, 10, 10]), 0.9),
            _det(1, 1, _to_xywh([20, 20, 30, 30]), 0.8),
            _det(2, 0, _to_xywh([50, 50, 60, 60]), 0.7),
        ],
        [
            _gt(1, 0, _to_xywh([0, 0, 10, 10])),
            _gt(1, 1, _to_xywh([20, 20, 30, 30])),
            _gt(2, 0, _to_xywh([50, 50, 60, 60])),
        ],
        bbox_format="xywh",
    )
    assert xywh_result["mAP"] == pytest.approx(result["mAP"])
    assert xywh_result["ap_per_class"] == pytest.approx(result["ap_per_class"])


def test_voc_map_ignores_detections_matching_difficult_gt():
    gts = [
        _gt(1, 0, [0, 0, 10, 10]),
        _gt(1, 0, [50, 50, 60, 60], difficult=1),
    ]
    dets = [
        _det(1, 0, [50, 50, 60, 60], 0.99),  # matches difficult: ignored
        _det(1, 0, [0, 0, 10, 10], 0.95),  # TP
        _det(1, 0, [0, 0, 10, 10], 0.90),  # duplicate TP box: FP
    ]

    result = voc_map(dets, gts)

    assert result["mAP"] == pytest.approx(1.0)
    assert result["n_pos"] == {0: 1}
    # The ignored detection is absent from the precision/recall curves.
    assert len(result["precision"][0]) == 2
    np.testing.assert_allclose(result["recall"][0], [1.0, 1.0])
    np.testing.assert_allclose(result["precision"][0], [1.0, 0.5])


def test_voc_map_respects_per_image_max_dets():
    gts = [_gt(1, 0, [0, 0, 10, 10])]
    dets = [
        _det(1, 0, [100, 100, 110, 110], 0.9),  # higher-scoring FP
        _det(1, 0, [0, 0, 10, 10], 0.8),  # TP, dropped when max_dets=1
    ]

    assert voc_map(dets, gts)["mAP"] == pytest.approx(0.5)
    assert voc_map(dets, gts, max_dets=1)["mAP"] == pytest.approx(0.0)


def test_coco_perfect_predictions_all_metrics_and_shapes():
    gts = [
        _gt(1, 0, [0, 0, 10, 10]),  # small
        _gt(1, 1, [20, 20, 70, 70]),  # medium
        _gt(2, 2, [100, 100, 250, 250]),  # large
    ]
    dets = [
        _det(1, 0, [0, 0, 10, 10], 0.9),
        _det(1, 1, [20, 20, 70, 70], 0.8),
        _det(2, 2, [100, 100, 250, 250], 0.7),
    ]

    evaluator = COCOEvaluator(dets, gts)
    assert len(evaluator.iou_thresholds) == 10
    assert len(evaluator.recall_thresholds) == 101
    assert evaluator.precision is None
    with pytest.raises(RuntimeError, match="evaluate"):
        evaluator.accumulate()

    evaluator.evaluate().accumulate()
    assert evaluator.precision.shape == (10, 101, 3, 4, 3)
    assert evaluator.recall.shape == (10, 3, 4, 3)

    metrics = evaluator.summarize()
    expected_keys = {
        "AP",
        "AP50",
        "AP75",
        "APs",
        "APm",
        "APl",
        "AR1",
        "AR10",
        "AR100",
        "ARs",
        "ARm",
        "ARl",
    }
    assert set(metrics) == expected_keys
    for name in expected_keys:
        assert metrics[name] == pytest.approx(1.0, abs=1e-6), name

    # Default 101-point COCO interpolation uses all requested recall points.
    assert metrics["AP"] == pytest.approx(1.0, abs=1e-6)


def test_coco_xywh_input_matches_xyxy():
    box = [32, 48, 100, 100]
    gts = [_gt(1, 0, box)]
    dets = [_det(1, 0, box, 0.9)]

    xyxy = coco_map(dets, gts)
    xywh = coco_map(
        [_det(1, 0, _to_xywh(box), 0.9)],
        [_gt(1, 0, _to_xywh(box))],
        bbox_format="xywh",
    )

    assert set(xywh) == set(xyxy)
    for name in xyxy:
        assert xywh[name] == pytest.approx(xyxy[name], abs=1e-6)


def test_coco_uses_101_point_interpolation_for_incomplete_recall():
    gts = [_gt(1, 0, [0, 0, 10, 10]), _gt(1, 0, [20, 0, 30, 10])]
    dets = [_det(1, 0, [0, 0, 10, 10], 0.9)]

    metrics = coco_map(dets, gts)
    expected_ap = 51.0 / 101.0  # recall thresholds 0.00..0.50 are achievable

    assert metrics["AP"] == pytest.approx(expected_ap, abs=1e-6)
    assert metrics["AP50"] == pytest.approx(expected_ap, abs=1e-6)
    assert metrics["AR100"] == pytest.approx(0.5)

    evaluator = COCOEvaluator(dets, gts).evaluate().accumulate()
    sampled = evaluator.precision[0, :, 0, 0, 2]
    assert np.count_nonzero(sampled > 0) == 51
    assert sampled[0] == pytest.approx(1.0, abs=1e-6)
    assert sampled[50] == pytest.approx(1.0, abs=1e-6)
    assert sampled[51] == 0.0
    assert sampled[100] == 0.0


def test_coco_iou_threshold_sweep():
    gts = [_gt(1, 0, [0, 0, 10, 10])]
    dets = [_det(1, 0, [0, 0, 9, 9], 0.9)]  # IoU = 0.81

    metrics = coco_map(dets, gts)

    # Matches at 0.50, 0.55, ..., 0.80 (7 of 10 IoU thresholds).
    assert metrics["AP"] == pytest.approx(0.7)
    assert metrics["AP50"] == pytest.approx(1.0)
    assert metrics["AP75"] == pytest.approx(1.0)
    assert metrics["AR100"] == pytest.approx(0.7)


def test_coco_max_dets_controls_ar_and_can_limit_ap():
    gts = [_gt(1, 0, [0, 0, 10, 10]), _gt(1, 0, [20, 0, 30, 10])]
    dets = [
        _det(1, 0, [100, 100, 110, 110], 0.99),  # FP, top-scored
        _det(1, 0, [0, 0, 10, 10], 0.9),
        _det(1, 0, [20, 0, 30, 10], 0.8),
    ]

    metrics = coco_map(dets, gts)
    assert metrics["AR1"] == 0.0
    assert metrics["AR10"] == pytest.approx(1.0)
    assert metrics["AR100"] == pytest.approx(1.0)
    assert metrics["AP"] == pytest.approx(2.0 / 3.0, abs=1e-6)

    limited = coco_map(dets, gts, max_dets=1)
    assert limited["AR1"] == 0.0
    assert limited["AP"] == 0.0


def test_coco_crowd_gt_absorbs_multiple_detections():
    gts = [
        _gt(1, 0, [0, 0, 100, 100], iscrowd=1),
        _gt(1, 0, [200, 200, 210, 210]),
    ]
    dets = [
        _det(1, 0, [0, 0, 10, 10], 0.99),
        _det(1, 0, [90, 90, 100, 100], 0.95),
        _det(1, 0, [200, 200, 210, 210], 0.9),
    ]

    metrics = coco_map(dets, gts)

    assert metrics["AP"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["AP50"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["AP75"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["AR100"] == pytest.approx(1.0)


def test_coco_uses_provided_gt_area_for_area_bins():
    gts = [
        # Both boxes are large, but the explicit COCO-style area fields put
        # them in the small and medium bands respectively.
        _gt(1, 0, [0, 0, 100, 100], area=100.0),
        _gt(1, 1, [0, 0, 10, 10], area=5000.0),
    ]
    dets = [
        _det(1, 0, [0, 0, 100, 100], 0.9),
        _det(1, 1, [0, 0, 10, 10], 0.8),
    ]

    metrics = coco_map(dets, gts)

    assert metrics["APs"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["APm"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["APl"] == -1.0


def test_coco_matches_categories_and_counts_detections_on_images_without_gt():
    gts = [_gt(1, 0, [0, 0, 10, 10])]

    wrong_category = coco_map(
        [_det(1, 1, [0, 0, 10, 10], 0.9)],
        gts,
    )
    assert wrong_category["AP"] == 0.0
    assert wrong_category["AR100"] == 0.0

    dets = [
        _det(1, 0, [0, 0, 10, 10], 0.9),  # TP
        _det(2, 0, [0, 0, 10, 10], 0.95),  # FP on an image present only in dets
    ]
    metrics = coco_map(dets, gts)
    assert metrics["AP"] == pytest.approx(0.5)
    assert metrics["AR100"] == pytest.approx(1.0)


def test_empty_detections_score_zero_for_voc_and_coco():
    gts = [_gt(1, 0, [0, 0, 10, 10])]

    voc = voc_map([], gts)
    assert voc["mAP"] == 0.0
    assert voc["ap_per_class"] == {0: 0.0}

    coco = coco_map([], gts)
    assert coco["AP"] == 0.0
    assert coco["AP50"] == 0.0
    assert coco["AR100"] == 0.0


def test_bbox_format_is_validated():
    with pytest.raises(ValueError, match="bbox_format"):
        voc_map([], [], bbox_format="cxcywh")
    with pytest.raises(ValueError, match="bbox_format"):
        coco_map([], [], bbox_format="cxcywh")
