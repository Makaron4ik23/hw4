"""Data loading, the fixed validation split and few-shot example selection."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = REPO_ROOT / "splits" / "val_ids.csv"
COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"


def find_data_dir() -> Path:
    """Kaggle input dir, or $HW4_DATA, or ./data."""
    env = os.environ.get("HW4_DATA")
    if env and Path(env, "train.csv").exists():
        return Path(env)
    for c in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        if "school-math" in c or "hw4" in c:
            return Path(c).parent
    for c in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        return Path(c).parent
    for c in [REPO_ROOT / "data", Path("data"), Path("../data_raw")]:
        if (c / "train.csv").exists():
            return c
    raise FileNotFoundError("train.csv not found: add the competition data as notebook input")


def load_raw():
    d = find_data_dir()
    train = pd.read_csv(d / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(d / "test.csv", dtype=str, keep_default_na=False)
    sample = pd.read_csv(d / "sample_submission.csv", dtype=str, keep_default_na=False)
    return train, test, sample


def make_split(train: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> pd.Series:
    """Stratified by skill. Only used once to create splits/val_ids.csv."""
    val = train.groupby("skill").sample(frac=frac, random_state=seed)
    return val["id"].sort_values().reset_index(drop=True)


def load_splits():
    """Returns (train_part, val_part, test, sample). The split is fixed in splits/val_ids.csv."""
    train, test, sample = load_raw()
    val_ids = set(pd.read_csv(SPLIT_FILE, dtype=str)["id"])
    tr = train[~train.id.isin(val_ids)].reset_index(drop=True)
    va = train[train.id.isin(val_ids)].reset_index(drop=True)
    return tr, va, test, sample


def parse_json_list(s: str):
    try:
        return json.loads(s) if s else []
    except Exception:
        return []


def fewshot_pool(train_part: pd.DataFrame, k: int = 3, seed: int = 0) -> dict:
    """k fixed examples per skill (fixed -> the prompt prefix is shared, vLLM caches it)."""
    pool = {}
    for skill, g in train_part.groupby("skill"):
        pool[skill] = g.sample(n=min(k, len(g)), random_state=seed).to_dict("records")
    return pool
