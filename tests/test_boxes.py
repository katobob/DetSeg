import numpy as np
import pytest
import torch
from torchvision.ops import batched_nms as torchvision_batched_nms
from torchvision.ops import box_iou as torchvision_box_iou
from torchvision.ops import nms as torchvision_nms

from metrics.boxes import batched_nms, box_iou, nms, nms_naive, soft_nms


def _random_boxes(rng, n, spread=100.0):
    xy = rng.uniform(0.0, spread, size=(n, 2))
    wh = rng.uniform(1.0, spread * 0.3, size=(n, 2))
    return np.concatenate((xy, xy + wh), axis=1)


def _torch_soft_nms_reference(
    boxes,
    scores,
    iou_threshold,
    sigma,
    method,
    score_threshold,
):
    """PyTorch reference for Soft-NMS, using torchvision's box IoU op."""
    boxes_t = torch.as_tensor(np.asarray(boxes, dtype=np.float64))
    scores_t = torch.as_tensor(np.asarray(scores, dtype=np.float64)).clone()
    alive = torch.ones(scores_t.numel(), dtype=torch.bool)
    keep = []
    kept_scores = []

    while bool(alive.any()):
        active = torch.nonzero(alive, as_tuple=False).flatten()
        best = int(active[torch.argmax(scores_t[active])])
        if float(scores_t[best]) <= score_threshold:
            break

        keep.append(best)
        kept_scores.append(float(scores_t[best]))
        alive[best] = False

        rest = torch.nonzero(alive, as_tuple=False).flatten()
        if rest.numel() == 0:
            break

        ious = torchvision_box_iou(boxes_t[best : best + 1], boxes_t[rest])[0]
        if method == "gaussian":
            weights = torch.exp(-(ious * ious) / sigma)
        else:
            weights = torch.ones_like(ious)
            decay = ious >= iou_threshold
            weights[decay] = 1.0 - ious[decay]

        scores_t[rest] = scores_t[rest] * weights
        alive[rest[scores_t[rest] <= score_threshold]] = False

    return (
        np.asarray(keep, dtype=np.int64),
        np.asarray(kept_scores, dtype=np.float64),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,m", [(0, 0), (0, 5), (5, 0), (1, 1), (4, 7), (64, 33)])
def test_box_iou_matches_torchvision(n, m, dtype):
    rng = np.random.default_rng(1000 + n * 100 + m)
    boxes1 = _random_boxes(rng, n).astype(dtype)
    boxes2 = _random_boxes(rng, m).astype(dtype)

    actual = box_iou(boxes1, boxes2)
    expected = torchvision_box_iou(
        torch.from_numpy(boxes1), torch.from_numpy(boxes2)
    ).numpy()

    assert actual.shape == (n, m)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)
    if actual.size:
        assert np.max(np.abs(actual - expected)) < 1e-6


def test_box_iou_degenerate_boxes_match_torchvision_nans():
    boxes = np.array(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]
    )
    actual = box_iou(boxes, boxes)
    expected = torchvision_box_iou(
        torch.from_numpy(boxes), torch.from_numpy(boxes)
    ).numpy()

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6, equal_nan=True)
    assert np.isnan(actual[0, 0])
    assert actual[1, 1] == pytest.approx(1.0, abs=1e-6)


def test_box_iou_rejects_invalid_shapes():
    with pytest.raises(ValueError, match=r"\(N, 4\)"):
        box_iou(np.zeros((3, 5)), np.zeros((2, 4)))


@pytest.mark.parametrize(
    "n,threshold",
    [(0, 0.5), (1, 0.5), (50, 0.5), (120, 0.3), (200, 0.0), (64, 1.0)],
)
def test_nms_matches_torchvision(n, threshold):
    rng = np.random.default_rng(2000 + n)
    boxes = _random_boxes(rng, n)
    scores = rng.random(n)

    actual = nms(boxes, scores, threshold)
    expected = torchvision_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), threshold
    ).numpy()

    assert np.array_equal(actual, expected)


def test_nms_threshold_is_strict_and_score_ties_are_stable():
    # IoU([0, 0, 2, 2], [0, 0, 2, 1]) is exactly 0.5: threshold 0.5 keeps both.
    boundary_boxes = np.array([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 1.0]])
    boundary_scores = np.array([0.9, 0.8])
    assert np.array_equal(
        nms(boundary_boxes, boundary_scores, 0.5),
        torchvision_nms(
            torch.from_numpy(boundary_boxes),
            torch.from_numpy(boundary_scores),
            0.5,
        ).numpy(),
    )

    # With equal scores, the torchvision CPU reference resolves ties by index;
    # box 0 must win and suppress box 2.
    tie_boxes = np.array(
        [
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [10.0, 10.0, 12.0, 12.0],
        ]
    )
    tie_scores = np.full(4, 0.8)
    actual = nms(tie_boxes, tie_scores, 0.5)
    expected = torchvision_nms(
        torch.from_numpy(tie_boxes), torch.from_numpy(tie_scores), 0.5
    ).numpy()
    assert np.array_equal(actual, expected)
    assert actual.tolist() == [0, 1, 3]


def test_nms_nan_scores_and_degenerate_iou_follow_torchvision():
    boxes = np.zeros((5, 4))
    scores = np.array([np.nan, 0.5, 0.9, np.nan, 0.1])

    actual = nms(boxes, scores, 0.5)
    expected = torchvision_nms(
        torch.from_numpy(boxes), torch.from_numpy(scores), 0.5
    ).numpy()

    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "n,threshold",
    [(0, 0.5), (60, 0.5), (150, 0.3), (400, 0.7)],
)
def test_batched_nms_matches_torchvision(n, threshold):
    rng = np.random.default_rng(3000 + n)
    boxes = _random_boxes(rng, n)
    scores = rng.random(n)
    idxs = rng.integers(0, 4, size=n)

    actual = batched_nms(boxes, scores, idxs, threshold)
    expected = torchvision_batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(idxs),
        threshold,
    ).numpy()

    assert np.array_equal(actual, expected)


def test_batched_nms_keeps_overlaps_across_classes_but_not_within_class():
    boxes = np.array(
        [
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 2.0, 2.0],
        ]
    )
    scores = np.array([0.9, 0.8, 0.7])
    idxs = np.array([0, 5, 0])

    actual = batched_nms(boxes, scores, idxs, 0.5)
    expected = torchvision_batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(idxs),
        0.5,
    ).numpy()

    assert np.array_equal(actual, expected)
    assert actual.tolist() == [0, 1]


def test_batched_nms_large_input_matches_torchvision_vanilla_branch():
    # torchvision switches from the coordinate trick to per-class NMS above
    # 4000 boxes on CPU; make sure both implementations agree across that path.
    rng = np.random.default_rng(3999)
    boxes = _random_boxes(rng, 4500)
    scores = rng.random(4500)
    idxs = rng.integers(0, 5, size=4500)

    actual = batched_nms(boxes, scores, idxs, 0.5)
    expected = torchvision_batched_nms(
        torch.from_numpy(boxes),
        torch.from_numpy(scores),
        torch.from_numpy(idxs),
        0.5,
    ).numpy()

    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "method,iou_threshold,sigma,score_threshold",
    [
        ("gaussian", 0.5, 0.5, 1e-3),
        ("gaussian", 0.1, 0.25, 0.2),
        ("linear", 0.5, 0.5, 1e-3),
        ("linear", 0.3, 0.5, 0.2),
    ],
)
def test_soft_nms_matches_torch_reference(
    method, iou_threshold, sigma, score_threshold
):
    rng = np.random.default_rng(4000 + int(iou_threshold * 100))
    boxes = _random_boxes(rng, 40)
    scores = rng.random(40)
    original_boxes = boxes.copy()
    original_scores = scores.copy()

    actual_keep, actual_scores = soft_nms(
        boxes,
        scores,
        iou_threshold=iou_threshold,
        sigma=sigma,
        method=method,
        score_threshold=score_threshold,
    )
    expected_keep, expected_scores = _torch_soft_nms_reference(
        boxes,
        scores,
        iou_threshold,
        sigma,
        method,
        score_threshold,
    )

    assert np.array_equal(actual_keep, expected_keep)
    np.testing.assert_allclose(
        actual_scores, expected_scores, rtol=0.0, atol=1e-6
    )
    if actual_scores.size:
        assert np.max(np.abs(actual_scores - expected_scores)) < 1e-6
    assert np.array_equal(boxes, original_boxes)
    assert np.array_equal(scores, original_scores)


def test_soft_nms_gaussian_uses_sigma_and_ignores_iou_threshold():
    boxes = np.array([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]])
    scores = np.array([0.9, 0.8])

    keep, decayed = soft_nms(
        boxes,
        scores,
        iou_threshold=0.99,
        sigma=0.5,
        method="gaussian",
        score_threshold=0.0,
    )

    # The IoU is 0.25. Gaussian Soft-NMS decays every remaining box, even
    # though 0.25 is below iou_threshold=0.99.
    assert keep.tolist() == [0, 1]
    expected_second = 0.8 * np.exp(-(0.25**2) / 0.5)
    np.testing.assert_allclose(
        decayed, [0.9, expected_second], rtol=0.0, atol=1e-6
    )


def test_soft_nms_drops_scores_at_or_below_the_threshold():
    boxes = np.array([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 2.0, 2.0]])
    scores = np.array([0.9, 0.5])

    keep, decayed = soft_nms(
        boxes, scores, score_threshold=0.5, method="linear"
    )

    assert keep.tolist() == [0]
    np.testing.assert_allclose(decayed, [0.9], rtol=0.0, atol=1e-6)


def test_soft_nms_validates_parameters():
    boxes = np.zeros((2, 4))
    scores = np.array([0.9, 0.8])

    with pytest.raises(ValueError, match="method"):
        soft_nms(boxes, scores, method="unknown")
    with pytest.raises(ValueError, match="sigma"):
        soft_nms(boxes, scores, method="gaussian", sigma=0.0)
    with pytest.raises(ValueError, match="scores"):
        soft_nms(boxes, scores[:-1])


@pytest.mark.parametrize(
    "n,threshold",
    [(0, 0.5), (1, 0.5), (20, 0.3), (60, 0.5), (80, 0.0), (40, 1.0)],
)
def test_nms_naive_matches_vectorized_nms(n, threshold):
    rng = np.random.default_rng(5000 + n)
    boxes = _random_boxes(rng, n)
    scores = rng.random(n)

    assert np.array_equal(
        nms_naive(boxes, scores, threshold),
        nms(boxes, scores, threshold),
    )


def test_nms_naive_tie_and_degenerate_cases_match_vectorized_nms():
    tie_boxes = np.array(
        [
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [10.0, 10.0, 12.0, 12.0],
        ]
    )
    assert np.array_equal(
        nms_naive(tie_boxes, np.full(4, 0.8), 0.5),
        nms(tie_boxes, np.full(4, 0.8), 0.5),
    )

    degenerate = np.zeros((5, 4))
    scores = np.array([np.nan, 0.5, 0.9, np.nan, 0.1])
    assert np.array_equal(
        nms_naive(degenerate, scores, 0.5),
        nms(degenerate, scores, 0.5),
    )


def test_nms_and_nms_naive_reject_mismatched_scores():
    boxes = np.zeros((3, 4))
    with pytest.raises(ValueError, match="scores"):
        nms(boxes, np.zeros(2), 0.5)
    with pytest.raises(ValueError, match="scores"):
        nms_naive(boxes, np.zeros(2), 0.5)
