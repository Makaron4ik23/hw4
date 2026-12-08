"""Accuracy tables, per-skill accuracy and typical-error analysis for saved predictions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_preds(path) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    for c in ("pred", "gold", "id"):
        if c in df:
            df[c] = df[c].astype(str)
    return df


def load_runs(folder, split="val") -> dict:
    """{run_name: preds} for every <tag>__<split>__<strategy>__n<k>.jsonl in folder."""
    out = {}
    for p in sorted(Path(folder).glob(f"*__{split}__*.jsonl")):
        out[p.stem.replace(f"__{split}__", " | ")] = load_preds(p)
    return out


def summary(runs: dict) -> pd.DataFrame:
    rows = []
    for name, df in runs.items():
        rows.append({"run": name, "accuracy": df.correct.mean(), "n_rows": len(df),
                     "no_answer": df.answers.map(lambda a: not any(a)).mean(),
                     "mean_agreement": df.agree.mean()})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)


def per_skill(runs: dict) -> pd.DataFrame:
    t = pd.DataFrame({name: df.groupby("skill").correct.mean() for name, df in runs.items()})
    t.loc["ALL"] = [df.correct.mean() for df in runs.values()]
    return t


def classify_error(row) -> str:
    if row["correct"]:
        return "correct"
    if not any(row["answers"]):
        errs = [e for e in row.get("errors", []) if e]
        return "no answer (code failed)" if errs else "no answer"
    try:
        te = json.loads(row["typical_errors"]) if row["typical_errors"] else []
    except Exception:
        te = []
    for t in te:
        if str(t.get("value")) == row["pred"]:
            return "typical: " + t.get("id", "?")
    return "other wrong"


def error_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["error_type"] = d.apply(classify_error, axis=1)
    return d


def error_summary(runs: dict) -> pd.DataFrame:
    t = {}
    for name, df in runs.items():
        e = error_table(df)
        t[name] = e[e.error_type != "correct"].error_type.value_counts()
    return pd.DataFrame(t).fillna(0).astype(int)


def heatmap(table: pd.DataFrame, path, title=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * table.shape[1], 0.32 * table.shape[0] + 1.5))
    im = ax.imshow(table.values, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index, fontsize=8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
