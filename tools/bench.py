"""Deterministic benchmark for sec19-pruning-sparsity-accuracy.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import prunemodel as mod

QUALITY_MIN = 0.85
SIZE_MAX = 128

def make_workload(seed, dims=32, support=8, records=420, queries=80, profile="base"):
    rnd = random.Random(seed)
    if profile == "dense":
        support = min(12, support + 4)
    elif profile == "sparse":
        support = max(4, support - 3)
    if support > dims:
        support = dims
    weights = [0.0] * dims
    for index in rnd.sample(range(dims), support):
        weights[index] = 3.0 if rnd.random() < 0.5 else -3.0

    def make_label(values):
        return 1 if sum(w * x for w, x in zip(weights, values)) >= 0 else -1

    samples = []
    for _ in range(records):
        values = [rnd.gauss(0.0, 1.0) for _ in range(dims)]
        samples.append((values, make_label(values)))
    qs = [[rnd.gauss(0.0, 1.0) for _ in range(dims)] for _ in range(queries)]
    truth = [make_label(query) for query in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert value in (1, -1), "sign value must be one or minus one"


SCENES = {
    "small": {'dims': 8, 'support': 5, 'records': 200, 'queries': 64},
    "large": {'dims': 40, 'support': 12, 'records': 900, 'queries': 96},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
