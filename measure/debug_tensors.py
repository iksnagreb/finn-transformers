import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _print_tensor(key: str, name: str, value: np.ndarray) -> None:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    print(
        f"{key} ({name}): shape={array.shape}, dtype={array.dtype}, "
        f"sha256={digest}"
    )
    if array.size <= 4096:
        print(np.array2string(
            array,
            threshold=array.size,
            max_line_width=120,
            precision=9,
            floatmode="unique",
        ))
    else:
        flattened = array.reshape(-1)
        print(
            f"preview first 16: {flattened[:16].tolist()}; "
            f"last 16: {flattened[-16:].tolist()}"
        )


def dump_first_sample(
    runtime: str,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    labels: Any,
) -> Path | None:
    dump_dir = os.environ.get("DEBUG_TENSOR_DUMP_DIR")
    print_dump = (
        bool(dump_dir)
        or os.environ.get("DEBUG_TENSOR_DUMP_STDOUT") == "1"
    )
    if not dump_dir and not print_dump:
        return None

    tensors: dict[str, np.ndarray] = {"labels": _to_numpy(labels)}
    for kind, values in (("input", inputs), ("output", outputs)):
        tensors[f"{kind}_names"] = np.asarray(list(values))
        for index, value in enumerate(values.values()):
            tensors[f"{kind}_{index}"] = _to_numpy(value)

    if print_dump:
        print(f"\n--- {runtime} first-sample tensors ---")
        for kind, values in (("input", inputs), ("output", outputs)):
            for index, (name, _) in enumerate(values.items()):
                _print_tensor(
                    f"{kind}_{index}",
                    name,
                    tensors[f"{kind}_{index}"],
                )
        _print_tensor("labels", "labels", tensors["labels"])

    if not dump_dir:
        return None

    directory = Path(dump_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{runtime}_first_sample.npz"
    np.savez_compressed(path, **tensors)
    print(f"Saved {runtime} first-sample tensors to {path}")
    return path
