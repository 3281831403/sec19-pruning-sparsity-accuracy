"""Prefix-feature sign scorer (initial implementation).

The decision rule is fitted on the first few feature dimensions only.  Low
dimension data is covered completely; higher dimensions are only partly seen.
"""

import struct

_MAGIC = b"PR1"
_CAPACITY = 8
_EPOCHS = 40
_RATE = 0.15


def fit(samples):
    rows = [([float(value) for value in features], 1.0 if int(label) > 0 else -1.0)
            for features, label in samples]
    dim = len(rows[0][0]) if rows else 0
    width = min(_CAPACITY, dim)
    weights = [0.0] * width
    if rows:
        for _ in range(_EPOCHS):
            mistakes = 0
            for features, label in rows:
                dot = 0.0
                for j in range(width):
                    dot += weights[j] * features[j]
                if label * dot <= 0.0:
                    mistakes += 1
                    for j in range(width):
                        weights[j] += label * features[j] * _RATE
            if not mistakes:
                break
    largest = max((abs(value) for value in weights), default=0.0)
    factor = (120.0 / largest) if largest > 0 else 0.0
    terms = []
    for j, value in enumerate(weights):
        quantized = int(round(value * factor))
        if quantized < -128:
            quantized = -128
        elif quantized > 127:
            quantized = 127
        terms.append((j, quantized))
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
