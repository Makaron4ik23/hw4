"""Run a model with one or more prompting strategies on val/test.

Example:
  python -m src.infer --model google/gemma-3-4b-it --tag gemma \
      --runs val:direct:1,val:cot:1,val:pot:1,val:pot:8 --out /kaggle/working/results/prompting

A run is  split:strategy:n  — n=1 is greedy decoding, n>1 is self-consistency
(n samples at temperature 0.7, majority vote over the parsed answers).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from .answers import canonical, extract_text_answer, majority_vote
from .data import fewshot_pool, load_splits
from .executor import extract_code, run_many
from .prompts import STRATEGIES, build_messages, parse_mode, spurious_round

MAX_TOKENS = {"direct": 32, "cot": 640, "fewshot_steps": 256, "pot": 384, "fewshot_pot": 384}
SC_TEMPERATURE = 0.7


def load_teacher_examples(path: str | None, train_part: pd.DataFrame, k: int = 3) -> dict:
    """Same-skill few-shot programs written by the teacher (verified), train part only."""
    if not path or not Path(path).exists():
        return {}
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    allowed = set(train_part.id)
    by_id = {}
    for r in rows:
        codes = [c for c in r.get("codes", []) if not spurious_round(c, r["statement"])]
        if r.get("source") == "train" and r["id"] in allowed and codes:
            by_id[r["id"]] = codes[0]
    tp = train_part[train_part.id.isin(by_id)].copy()
    tp["code"] = tp.id.map(by_id)
    return fewshot_pool(tp, k=k, seed=0)


def parse_outputs(texts: list, statement: str, mode: str):
    """Per-sample canonical answers (None if unreadable) and execution errors."""
    if mode == "text":
        return [canonical(extract_text_answer(t), statement) for t in texts], [""] * len(texts)
    codes = [extract_code(t) for t in texts]
    res = run_many(codes)
    answers, errors = [], []
    for t, c, r in zip(texts, codes, res):
        a = canonical(r["value"], statement) if r["ok"] else None
        answers.append(a)
        errors.append("" if a else (r.get("error") or "unparsed"))
    return answers, errors


def run_strategy(backend, df: pd.DataFrame, strategy: str, n: int, shots: dict, seed: int = 0) -> pd.DataFrame:
    mode = parse_mode(strategy)
    need_shots = STRATEGIES[strategy][2]
    convs = [build_messages(strategy, r.statement, shots.get(r.skill) if need_shots else None)
             for r in df.itertuples()]
    temp = 0.0 if n == 1 else SC_TEMPERATURE
    t0 = time.time()
    outs = backend.generate(convs, n=n, temperature=temp, max_tokens=MAX_TOKENS[strategy], seed=seed)
    gen_time = time.time() - t0
    recs = []
    for r, texts in zip(df.to_dict("records"), outs):
        answers, errors = parse_outputs(texts, r["statement"], mode)
        if not any(answers) and mode == "code":
            # code failed everywhere: last resort, read a number from the text
            answers = [canonical(extract_text_answer(t), r["statement"]) for t in texts]
        pred, agree = majority_vote(answers)
        rec = {"id": r["id"], "skill": r["skill"], "statement": r["statement"], "pred": pred,
               "agree": round(agree, 3), "answers": answers, "errors": errors, "outputs": texts}
        if "answer" in r:
            rec["gold"] = r["answer"]
            rec["correct"] = int(pred == r["answer"])
            rec["typical_errors"] = r.get("typical_errors", "")
        recs.append(rec)
    out = pd.DataFrame(recs)
    out.attrs["gen_time"] = gen_time
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-file", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N rows")
    args = ap.parse_args()

    from .llm import load_backend
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_part, val, test, sample = load_splits()
    if args.limit:
        val, test = val.head(args.limit), test.head(args.limit)
    shots = {"steps": fewshot_pool(train_part, k=3, seed=0),
             "teacher_code": load_teacher_examples(args.teacher_file, train_part, k=3)}

    runs = [r.split(":") for r in args.runs.split(",") if r]
    backend = load_backend(args.model, args.backend)
    for split, strategy, n in runs:
        n = int(n)
        kind = STRATEGIES[strategy][2]
        if kind == "teacher_code" and not shots["teacher_code"]:
            print(f"[skip] {strategy}: no teacher file", flush=True)
            continue
        df = val if split == "val" else test
        print(f"=== {args.tag} | {split} | {strategy} | n={n} | {len(df)} rows", flush=True)
        try:
            res = run_strategy(backend, df, strategy, n, shots.get(kind, {}) if kind else {})
        except Exception as e:  # one failed strategy must not kill the other runs
            print(f"    FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
            try:
                import gc, torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            continue
        name = f"{args.tag}__{split}__{strategy}__n{n}"
        res.to_json(out_dir / f"{name}.jsonl", orient="records", lines=True, force_ascii=False)
        row = {"tag": args.tag, "model": args.model, "split": split, "strategy": strategy, "n": n,
               "rows": len(res), "gen_time_s": round(res.attrs["gen_time"], 1),
               "no_answer": round(float((res.answers.map(lambda a: not any(a))).mean()), 4)}
        if split == "val":
            row["accuracy"] = round(float(res.correct.mean()), 4)
            print(f"    accuracy = {row['accuracy']:.4f}  ({row['gen_time_s']}s)", flush=True)
        else:
            sub = sample[["id"]].merge(res[["id", "pred"]], on="id", how="left")
            sub["answer"] = sub.pred.fillna("0").replace("", "0")
            sub[["id", "answer"]].to_csv(out_dir / f"submission__{name}.csv", index=False)
            print(f"    wrote submission__{name}.csv", flush=True)
        mpath = out_dir / "metrics.csv"
        pd.DataFrame([row]).to_csv(mpath, mode="a", header=not mpath.exists(), index=False)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
