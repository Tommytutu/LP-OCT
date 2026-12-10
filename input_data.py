"""Content checksum for the four arrays in a processed benchmark dataset."""

import hashlib
import json
import numpy as np


def matrix_digest(arrays):
    h = hashlib.sha256()
    for name in ("X", "y", "feature_names", "label_names"):
        a = np.ascontiguousarray(arrays[name])
        descriptor = json.dumps([name, a.dtype.str, a.shape], separators=(",", ":")).encode("ascii")
        h.update(len(descriptor).to_bytes(4, "little"))
        h.update(descriptor)
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()
