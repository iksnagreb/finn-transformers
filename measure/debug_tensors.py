import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def dump_first_sample(
    runtime: str,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    labels: Any,
) -> Path | None:
    dump_dir = os.environ.get("DEBUG_TENSOR_DUMP_DIR")
    if not dump_dir:
        return None

    directory = Path(dump_dir)
    directory.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, np.ndarray] = {"labels": _to_numpy(labels)}
    for kind, values in (("input", inputs), ("output", outputs)):
        tensors[f"{kind}_names"] = np.asarray(list(values))
        for index, value in enumerate(values.values()):
            tensors[f"{kind}_{index}"] = _to_numpy(value)

    path = directory / f"{runtime}_first_sample.npz"
    np.savez_compressed(path, **tensors)
    print(f"Saved {runtime} first-sample tensors to {path}")
    return path
