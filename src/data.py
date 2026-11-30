"""Data loading. By default, test-split rows are filtered out while reading
(chunked reading), so they are never kept in memory."""
import pandas as pd
from config import ARMS_CSV, PAIRS_CSV, DEV_SPLITS


def _read(path, splits):
    chunks = []
    for ch in pd.read_csv(path, chunksize=50_000, low_memory=False):
        chunks.append(ch[ch["split"].isin(splits)])
    return pd.concat(chunks, ignore_index=True)


def load_arms(splits=DEV_SPLITS):
    return _read(ARMS_CSV, splits)


def load_pairs(splits=DEV_SPLITS):
    return _read(PAIRS_CSV, splits)
