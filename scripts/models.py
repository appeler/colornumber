"""models.py maps training surnames to character features and five logits.
The MLP uses counts. The sequence models read ordered character pairs.
"""

import math

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from .data import GROUPS

PAD = 0  # Index 1 is reserved for unseen pairs.


def vocabulary(names: list[str], sequence: bool) -> CountVectorizer:
    return CountVectorizer(
        analyzer="char",
        ngram_range=(2 if sequence else 1, 2),
        lowercase=False,
        min_df=3,
        dtype=np.float32,
    ).fit(names)


def encode(names: list[str], vectorizer: CountVectorizer, sequence: bool):
    if not sequence:
        return vectorizer.transform(names)
    analyze = vectorizer.build_analyzer()
    vocab = vectorizer.vocabulary_
    rows = [
        torch.tensor([vocab.get(pair, -1) + 2 for pair in analyze(name)])
        for name in names
    ]
    return pad_sequence(rows, batch_first=True, padding_value=PAD)


def mlp(size: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(size, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, len(GROUPS)),
    )


class SequenceModel(nn.Module):
    def __init__(self, kind: str, size: int, width: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(size + 2, width, padding_idx=PAD)
        if kind == "lstm":
            self.encoder = nn.LSTM(width, width, num_layers=2, batch_first=True)
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                width, nhead=4, dim_feedforward=2 * width, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=2, enable_nested_tensor=False
            )
        else:
            raise ValueError(kind)
        self.output = nn.Linear(width, len(GROUPS))

    def forward(self, tokens: Tensor) -> Tensor:
        values = self.embedding(tokens)
        mask = tokens == PAD
        lengths = (~mask).sum(1)
        if isinstance(self.encoder, nn.LSTM):
            states, _ = self.encoder(values)
            pooled = states[torch.arange(len(tokens)), lengths - 1]
        else:
            # Position runs along the name, independent of the batch row.
            width = values.size(2)
            positions = torch.arange(values.size(1))[:, None]
            angles = positions * torch.exp(
                torch.arange(0, width, 2) * (-math.log(10000) / width)
            )
            encoding = torch.stack([angles.sin(), angles.cos()], dim=2).flatten(1)
            states = self.encoder(values + encoding, src_key_padding_mask=mask)
            pooled = states.masked_fill(mask.unsqueeze(2), 0).sum(1) / lengths[:, None]
        return self.output(pooled)
