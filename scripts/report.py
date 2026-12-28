"""report.py reads the study scores and the keyed test predictions.
Write aggregate results without publishing names or model weights.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import GROUPS
from .metrics import score

LABELS = {
    "mean": "Training mean",
    "mlp": "MLP, shares",
    "mlp_mode": "MLP, modal group",
    "lstm": "LSTM",
    "transformer": "Transformer",
}


def report(source: Path, destination: Path) -> None:
    scores = pd.read_csv(source / "scores.csv", index_col="model")
    if list(scores.index) != list(LABELS):
        raise ValueError("Run the complete experiment before generating the report")
    test = pd.read_parquet(source / "observed.parquet")
    shares = {"Observed": test.mean()}
    for kind in list(LABELS)[1:]:
        prediction = pd.read_parquet(source / f"{kind}.parquet")
        expected = pd.Series(score(test, prediction))
        np.testing.assert_allclose(scores.loc[kind], expected, atol=1e-8, rtol=0)
        shares[LABELS[kind]] = prediction.astype(float).mean()
    means = 100 * pd.DataFrame(shares).T[GROUPS]
    means.columns = ["Asian", "Hispanic", "NH Black", "NH White", "Other"]
    comparison = scores.rename(index=LABELS)[["mae_pp", "mse", "mode_accuracy"]].copy()
    comparison["mode_accuracy"] *= 100
    comparison.columns = ["MAE (points)", "MSE", "Modal accuracy (%)"]
    comparison.index.name = "Model"
    destination.mkdir(exist_ok=True)
    scores.to_csv(destination / "scores.csv", float_format="%.8f")
    destination.joinpath("README.md").write_text(
        "# Florida surname predictions\n\n"
        f"Each of the {len(test):,} test surnames counts once. Mean absolute error "
        "(MAE) is in percentage points. Mean squared error (MSE) uses shares "
        "between zero and one and gives more weight to large misses. Both "
        "average over all five groups. Modal accuracy uses the "
        f"{int(scores.unique_modes.iloc[0]):,} surnames with a unique largest "
        "group.\n\n"
        + comparison.to_markdown(floatfmt=("", ".2f", ".4f", ".2f"))
        + "\n\n## Mean share across test surnames (%)\n\n"
        "Each row averages the five shares over the same surnames. A model can "
        "be close on average and still make large errors for individual names. "
        "NH means non-Hispanic.\n\n"
        + means.to_markdown(floatfmt=".2f")
        + "\n\n[Errors by group](scores.csv) · [Study design](../README.md)\n"
    )


if __name__ == "__main__":
    report(Path("data/results"), Path("results"))
