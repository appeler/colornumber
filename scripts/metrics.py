"""metrics.py checks keys and distributions before calculating test errors."""

import numpy as np
import pandas as pd

from .data import GROUPS


def score(test: pd.DataFrame, prediction: pd.DataFrame) -> dict[str, float]:
    if not prediction.index.equals(test.index) or not test.index.is_unique:
        raise ValueError("Surnames or their order differ")
    for frame in [test, prediction]:
        values = frame.to_numpy()
        if (
            list(frame) != GROUPS
            or not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid shares or group order")
    error = (test - prediction).abs()
    truth = test.to_numpy()
    unique = (truth == truth.max(axis=1, keepdims=True)).sum(axis=1) == 1
    hits = truth.argmax(1) == prediction.to_numpy().argmax(1)
    return {
        "n": len(test),
        "mae_pp": 100 * error.to_numpy().mean(),
        "mse": (error.to_numpy() ** 2).mean(),
        "unique_modes": unique.sum(),
        "mode_accuracy": hits[unique].mean() if unique.any() else np.nan,
        **{f"{key}_mae_pp": 100 * error[key].mean() for key in GROUPS},
    }
