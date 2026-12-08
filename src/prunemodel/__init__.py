"""Prefix-feature sign scorer (width-aware implementation).

The decision rule is fitted on *all* feature dimensions, then pruned to the
strongest terms so the serialized archive stays within the size budget even
when the upstream feature width grows.  Narrow vectors keep their tiny
archive; wide vectors trade bytes for coverage instead of silently dropping
every dimension past the first few.
"""

import struct

_MAGIC = b"PR1"
_HEADER = len(_MAGIC) + 1  # magic + term count
_BYTES_PER_TERM = 2        # dimension index + quantized weight
_SIZE_MAX = 128
_MAX_TERMS = (_SIZE_MAX - _HEADER) // _BYTES_PER_TERM
_EPOCHS = 60
_RATE = 0.15


def fit(samples):
    rows = [([float(value) for value in features], 1.0 if int(label) > 0 else -1.0)
            for features, label in samples]
    dim = len(rows[0][0]) if rows else 0
    weights = [0.0] * dim
    if rows:
        # Averaged perceptron over the full feature width: the average of the
        # per-update weight vectors generalizes far better than the final
        # iterate, which matters once the dimension grows past a handful.
        total = [0.0] * dim
        steps = 0
        for _ in range(_EPOCHS):
            mistakes = 0
            for features, label in rows:
                dot = 0.0
                for j in range(dim):
                    dot += weights[j] * features[j]
                if label * dot <= 0.0:
                    mistakes += 1
                    for j in range(dim):
                        weights[j] += label * features[j] * _RATE
                for j in range(dim):
                    total[j] += weights[j]
                steps += 1
            if not mistakes:
                break
        if steps:
            weights = [value / steps for value in total]
    largest = max((abs(value) for value in weights), default=0.0)
    factor = (120.0 / largest) if largest > 0 else 0.0
    terms = []
    for j, value in enumerate(weights):
        quantized = int(round(value * factor))
        if quantized < -128:
            quantized = -128
        elif quantized > 127:
            quantized = 127
        if quantized:
            terms.append((j, quantized))
    # Keep only the strongest terms so the archive never exceeds the budget,
    # no matter how wide the upstream feature vector gets.
    if len(terms) > _MAX_TERMS:
        terms = sorted(terms, key=lambda term: (-abs(term[1]), term[0]))[:_MAX_TERMS]
        terms.sort(key=lambda term: term[0])
    return {"terms": terms}


def score(model, queries):
    terms = model["terms"]
    out = []
    for query in queries:
        total = 0.0
        for j, weight in terms:
            total += weight * float(query[j])
        out.append(1 if total >= 0.0 else -1)
    return out


def serialize(model):
    terms = model["terms"]
    body = bytearray()
    for j, weight in terms:
        body.append(j & 0xFF)
        body.append(weight & 0xFF)
    return _MAGIC + struct.pack(">B", len(terms)) + bytes(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported scorer format")
    count = data[3]
    terms = []
    for index in range(count):
        j = data[4 + 2 * index]
        raw = data[5 + 2 * index]
        terms.append((j, raw - 256 if raw > 127 else raw))
    return {"terms": terms}
