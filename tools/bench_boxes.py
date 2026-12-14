"""Benchmark vectorized NMS against the scalar-Python reference.

Run from the repository root:

    python tools/bench_boxes.py
    python tools/bench_boxes.py --num-boxes 10000 --repeat 3

The default workload is 10,000 disjoint boxes, so every box is kept and the
naive reference must evaluate the full O(N^2) number of box pairs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.boxes import nms, nms_naive  # noqa: E402


def make_disjoint_boxes(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Create ``n`` non-overlapping 5x5 boxes on a 10-pixel grid."""
    side = int(np.ceil(np.sqrt(n)))
    index = np.arange(n, dtype=np.float64)
    xy = np.column_stack(((index % side) * 10.0, (index // side) * 10.0))
    boxes = np.column_stack((xy, xy + 5.0))
    scores = np.random.default_rng(seed).random(n)
    return boxes, scores


def benchmark(
    n: int = 10_000,
    seed: int = 0,
    repeat: int = 3,
    iou_threshold: float = 0.5,
) -> dict[str, float | int | bool]:
    """Time both NMS implementations and verify that they return the same keep."""
    boxes, scores = make_disjoint_boxes(n, seed=seed)

    vector_times = []
    vector_keep = None
    for _ in range(repeat):
        start = time.perf_counter()
        vector_keep = nms(boxes, scores, iou_threshold)
        vector_times.append(time.perf_counter() - start)

    start = time.perf_counter()
    naive_keep = nms_naive(boxes, scores, iou_threshold)
    naive_time = time.perf_counter() - start

    vector_time = min(vector_times)
    return {
        "n": n,
        "kept": len(vector_keep),
        "repeat": repeat,
        "vectorized_seconds": vector_time,
        "naive_seconds": naive_time,
        "speedup": naive_time / vector_time,
        "same_output": bool(np.array_equal(vector_keep, naive_keep)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--num-boxes", type=int, default=10_000)
    parser.add_argument("--repeat", type=int, default=3, help="vectorized runs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num_boxes <= 0:
        parser.error("--num-boxes must be positive")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")

    result = benchmark(args.num_boxes, seed=args.seed, repeat=args.repeat)
    print(
        f"NMS benchmark: n={result['n']}, kept={result['kept']} "
        "(all boxes are disjoint)"
    )
    print(
        f"  NumPy vectorized: {result['vectorized_seconds']:.6f} s "
        f"(best of {result['repeat']})"
    )
    print(f"  naive Python loop: {result['naive_seconds']:.6f} s")
    print(f"  speedup: {result['speedup']:.1f}x")
    print(f"  outputs match: {result['same_output']}")
    if not result["same_output"]:
        raise SystemExit("NMS outputs differ; timing is not comparable")


if __name__ == "__main__":
    main()
