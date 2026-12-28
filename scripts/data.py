"""data.py builds one row per surname from Florida registration records.
The output is an in-memory table of five shares indexed by surname.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

GROUPS = ["asian", "hispanic", "nh_black", "nh_white", "other"]


def counts_by_name(records: pd.DataFrame) -> pd.DataFrame:
    """Retain all known responses within each eligible surname."""
    race = records.race.replace({"native_indian": "other", "multi_racial": "other"})
    unexpected = set(race.dropna().unique()) - set(GROUPS) - {"unknown", ""}
    if unexpected:
        raise ValueError(f"Unexpected race codes {unexpected}")
    names = records.name_last.str.strip().str.lower()
    valid = names.str.len().gt(1) & race.isin(GROUPS)
    counts = (
        records.loc[valid]
        .assign(name_last=names[valid], race=race[valid])
        .groupby(["name_last", "race"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=GROUPS, fill_value=0)
    )
    if counts.to_numpy().sum() != valid.sum():
        raise ValueError("Grouping changed the number of known responses")
    return counts


def shares(counts: pd.DataFrame) -> pd.DataFrame:
    # Filtering individual cells would turn a 9-to-1 split into 100% and 0%.
    totals = counts.sum(axis=1)
    eligible = counts[totals >= 5]
    logging.info(
        "%s surnames, %s known responses retained",
        f"{len(eligible):,}",
        f"{eligible.to_numpy().sum():,}",
    )
    return eligible.div(totals.loc[eligible.index], axis=0)


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not table.index.is_unique:
        raise ValueError("Expected one row per surname")
    return train_test_split(table.sort_index(), test_size=0.2, random_state=21)


def load(path: Path) -> pd.DataFrame:
    # Preserve literal names like NA. The source marks unknown responses explicitly.
    records = pd.read_csv(
        path,
        usecols=["name_last", "race"],
        dtype="string[pyarrow]",
        keep_default_na=False,
    )
    logging.info("%s records", f"{len(records):,}")
    return shares(counts_by_name(records))
