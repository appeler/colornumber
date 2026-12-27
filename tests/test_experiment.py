"""End-to-end checks for surname pairing, target construction and scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.data import GROUPS, counts_by_name, shares, split
from scripts.experiment import MODELS, batch, run, targets
from scripts.metrics import score
from scripts.models import SequenceModel, encode, vocabulary
from scripts.report import report


def test_threshold_is_per_name_and_unknown_is_excluded():
    records = pd.DataFrame(
        {
            "name_last": [" Ab "] * 9
            + ["AB", "ab", "a", "", None]
            + ["NA"] * 5
            + ["cd"] * 4,
            "race": ["asian"] * 9
            + ["nh_black", "unknown", "other", "other", "other"]
            + ["native_indian", "multi_racial", "other", "hispanic", "nh_white"]
            + ["asian"] * 4,
        }
    )
    table = shares(counts_by_name(records))
    assert list(table.index) == ["ab", "na"]
    np.testing.assert_allclose(table.loc["ab"], [0.9, 0, 0.1, 0, 0])
    np.testing.assert_allclose(table.loc["na"], [0, 0.2, 0, 0.2, 0.6])
    with pytest.raises(ValueError):
        counts_by_name(records.assign(race="typo"))


@pytest.mark.parametrize("sequence", [False, True])
def test_shuffled_features_and_targets_both_follow_the_key(sequence):
    names = [f"row{i:02}" for i in range(100)]
    table = pd.DataFrame(
        [[i / 100, 1 - i / 100, 0, 0, 0] for i in range(100)],
        index=names,
        columns=GROUPS,
    )
    train, test = split(table)
    assert set(train.index).isdisjoint(test.index)
    assert len(test) == 20
    pd.testing.assert_frame_equal(test, split(table.iloc[::-1])[1])
    vectorizer = vocabulary(train.index.tolist(), sequence)
    assert "zz" not in vectorizer.vocabulary_
    for part in [train, test]:
        x = encode(part.index.tolist(), vectorizer, sequence)
        y = targets(part, False)
        for i, name in enumerate(part.index):
            assert y[i, 0].item() == pytest.approx(int(name[3:]) / 100)
            if sequence:
                expected = [
                    vectorizer.vocabulary_.get(name[j : j + 2], -1) + 2
                    for j in range(len(name) - 1)
                ]
            else:
                expected = vectorizer.transform([name]).toarray()[0]
            np.testing.assert_array_equal(batch(x, torch.tensor([i]))[0], expected)
    if sequence:
        assert encode(["zz"], vectorizer, True).item() == 1
    else:
        assert encode(["zz"], vectorizer, False).nnz == 0


@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_padding_and_batch_position_do_not_change_predictions(kind):
    model = SequenceModel(kind, 10).eval()
    alone = model(torch.tensor([[2, 3]]))[0]
    together = model(torch.tensor([[2, 1, 5, 3], [2, 3, 0, 0]]))[1]
    torch.testing.assert_close(alone, together)


def test_metrics_detect_row_and_column_permutations_and_invalid_shares():
    y = pd.DataFrame([[0.9, 0.1, 0, 0, 0], [0, 0, 0, 0.5, 0.5]], columns=GROUPS)
    p = y.copy()
    p.iloc[0, :2] = [0.6, 0.4]
    assert score(y, p)["mae_pp"] == pytest.approx(6)
    assert score(y, p)["mode_accuracy"] == 1
    assert score(y, p)["unique_modes"] == 1
    torch.testing.assert_close(
        targets(y, True)[1], torch.tensor([0.0, 0.0, 0.0, 0.5, 0.5])
    )
    for bad in [p.iloc[::-1], p.iloc[:, ::-1], p * 2, p * np.nan, p.assign(asian=-0.2)]:
        with pytest.raises(ValueError):
            score(y, bad)


def test_all_models_use_the_same_held_out_surnames(tmp_path):
    source = tmp_path / "input.csv.gz"
    records = pd.DataFrame(
        [(f"test{i}", GROUPS[i % 5]) for i in range(101) for _ in range(5)],
        columns=["name_last", "race"],
    )
    records.to_csv(source, index=False)
    results = run(source, tmp_path, MODELS, epochs=1)
    assert results.n.eq(21).all()
    results.to_csv(tmp_path / "scores.csv")
    report(tmp_path, tmp_path / "public")
    assert "21 test surnames" in (tmp_path / "public/README.md").read_text()
    test = pd.read_parquet(tmp_path / "observed.parquet")
    for kind in MODELS:
        predictions = pd.read_parquet(tmp_path / f"{kind}.parquet")
        assert score(test, predictions)["mae_pp"] == results.loc[kind, "mae_pp"]
        assert (
            torch.load(tmp_path / f"{kind}.pt", weights_only=True)["groups"] == GROUPS
        )


def test_notebooks_use_shared_experiment_without_stale_output():
    for path in Path("notebooks").glob("*.ipynb"):
        cells = json.loads(path.read_text())["cells"]
        assert all(not cell.get("outputs") for cell in cells)
        assert any("scripts.experiment" in "".join(cell["source"]) for cell in cells)
