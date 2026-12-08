"""Public acceptance tests for sec19-pruning-sparsity-accuracy.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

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


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_pruned_scorer():
    assert_balanced(1901, dims=32, support=8, records=420, queries=80)


def test_wide_dense_support():
    assert_balanced(1902, dims=40, support=12, records=600)


def test_narrow_sparse_support():
    assert_balanced(1903, dims=28, support=6, records=360)


def test_sign_roundtrip():
    workload = make_workload(1904, dims=36, support=10, records=480)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_dense_profile():
    assert_balanced(1905, dims=32, support=8, records=520, queries=96, profile='dense')

