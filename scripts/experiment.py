"""experiment.py compares predictions of five shares on a shared surname split.
Write models and held-out predictions locally, then report aggregate errors.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from torch import Tensor, nn

from .data import GROUPS, load, split
from .metrics import score
from .models import SequenceModel, encode, mlp, vocabulary

MODELS = ["mlp", "mlp_mode", "lstm", "transformer"]
BATCH = 512


def batch(features: Tensor | csr_matrix, rows: Tensor) -> Tensor:
    if isinstance(features, Tensor):
        selected = features[rows]
        return selected[:, : selected.ne(0).sum(1).max()]
    return torch.from_numpy(features[rows.numpy()].toarray())


def targets(train: pd.DataFrame, mode: bool) -> Tensor:
    values = torch.tensor(train[GROUPS].to_numpy(), dtype=torch.float32)
    if mode:
        # Share the target equally among tied modes instead of using column order.
        top = (values == values.amax(dim=1, keepdim=True)).float()
        return top / top.sum(dim=1, keepdim=True)
    return values


def fit(
    kind: str, train: pd.DataFrame, output: Path, epochs: int
) -> tuple[nn.Module, CountVectorizer]:
    torch.manual_seed(42)
    sequence = kind in ("lstm", "transformer")
    names = train.index.tolist()
    vectorizer = vocabulary(names, sequence)
    features = encode(names, vectorizer, sequence)
    y = targets(train, kind == "mlp_mode")
    size = len(vectorizer.vocabulary_)
    model = SequenceModel(kind, size) if sequence else mlp(size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss = nn.MSELoss()
    for epoch in range(epochs):
        total = 0.0
        for rows in torch.randperm(len(train)).split(BATCH):
            optimizer.zero_grad()
            estimates = model(batch(features, rows)).softmax(1)
            error = loss(estimates, y[rows])
            error.backward()
            optimizer.step()
            total += error.item() * len(rows)
        logging.info("%s epoch %d training MSE %.6f", kind, epoch + 1, total / len(y))
    torch.save(
        {
            "state": model.state_dict(),
            "groups": GROUPS,
            "kind": kind,
            "vocabulary": vectorizer.vocabulary_,
            "epochs": epochs,
        },
        output / f"{kind}.pt",
    )
    return model, vectorizer


@torch.inference_mode()
def predict(
    model: nn.Module, vectorizer: CountVectorizer, index: pd.Index
) -> pd.DataFrame:
    model.eval()
    features = encode(index.tolist(), vectorizer, isinstance(model, SequenceModel))
    probs = torch.cat(
        [
            model(batch(features, rows)).softmax(1)
            for rows in torch.arange(len(index)).split(BATCH)
        ]
    )
    return pd.DataFrame(probs.numpy(), index=index, columns=GROUPS)


def run(path: Path, output: Path, models: list[str], epochs: int = 10) -> pd.DataFrame:
    train, test = split(load(path))
    logging.info("%d training and %d test surnames", len(train), len(test))
    output.mkdir(parents=True, exist_ok=True)
    baseline = pd.DataFrame(
        np.tile(train.mean().to_numpy(), (len(test), 1)),
        index=test.index,
        columns=GROUPS,
    )
    scores = {"mean": score(test, baseline)}
    test.to_parquet(output / "observed.parquet")
    for kind in models:
        model, vectorizer = fit(kind, train, output, epochs)
        prediction = predict(model, vectorizer, test.index)
        prediction.to_parquet(output / f"{kind}.parquet")
        scores[kind] = score(test, prediction)
        logging.info("%s test MAE %.4f pp", kind, scores[kind]["mae_pp"])
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(4)
    results = run(args.input, args.output, args.models)
    results.to_csv(args.output / "scores.csv", float_format="%.8f")
    print(results.to_string())
