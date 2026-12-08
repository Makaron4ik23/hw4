"""Teacher data from an open model (Qwen3, non-thinking mode).

1. Distillation data: the teacher writes PoT programs for the train part (never
   for val/test). We execute every program and keep only those whose result
   equals the gold answer.
2. Synthetic data: the teacher invents new problems of each skill (from a few
   train examples), then solves each one 5 times with PoT; a problem is kept only
   if >= 4 of 5 executed programs agree. Problems whose text matches any
   train/val/test statement are dropped.

Output (in --out): teacher_train.jsonl, synthetic.jsonl, teacher_stats.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from .answers import canonical
from .config import DATA_REPO, TEACHER
from .data import load_splits
from .executor import extract_code, run_many
from .prompts import build_messages

GEN_PROMPT = (
    "Ти складаєш задачі з математики для учнів 5 класу.\n"
    "Тема: «{title}».\n"
    "Ось приклади задач на цю тему:\n{examples}\n\n"
    "Склади {m} нових задач саме такого типу і такої самої складності українською мовою. "
    "Змінюй числа (а якщо в прикладах є сюжет — також сюжет і предмети). "
    "Кожна задача повинна мати одну правильну відповідь — число. "
    "Десяткові дроби записуй через кому, як у прикладах. Не пиши розв'язків і відповідей.\n"
    "Формат: нумерований список, одна задача в рядку:\n1. ...\n2. ..."
)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def solve(backend, df: pd.DataFrame, n: int, temperature: float = 0.7, seed: int = 0):
    """PoT samples -> list of (texts, codes, canonical answers) per row."""
    convs = [build_messages("pot", s) for s in df.statement]
    outs = backend.generate(convs, n=n, temperature=temperature, max_tokens=512, seed=seed)
    codes = [[extract_code(t) for t in o] for o in outs]
    flat = [c for cs in codes for c in cs]
    flat_res = run_many(flat)
    res, i = [], 0
    for st, cs in zip(df.statement, codes):
        ans = []
        for c in cs:
            r = flat_res[i]
            i += 1
            ans.append(canonical(r["value"], st) if r["ok"] else None)
        res.append((cs, ans))
    return res


def distill_train(backend, train_part, val, n, max_keep=2):
    rows, stats = [], {}
    todo = train_part
    for attempt, (nn, temp) in enumerate([(n, 0.7), (2 * n, 1.0)]):
        if todo.empty:
            break
        res = solve(backend, todo, nn, temp, seed=attempt)
        unsolved = []
        for r, (cs, ans) in zip(todo.to_dict("records"), res):
            good = []
            for c, a in zip(cs, ans):
                if a == r["answer"] and c and c.strip() not in good:
                    good.append(c.strip())
            if good:
                rows.append({"id": r["id"], "source": "train", "skill": r["skill"], "statement": r["statement"],
                             "answer": r["answer"], "codes": good[:max_keep],
                             "n_correct": sum(a == r["answer"] for a in ans), "n": nn})
            else:
                unsolved.append(r["id"])
        if attempt == 0:
            stats["train_sample_acc"] = round(sum(x["n_correct"] for x in rows) / (len(todo) * nn), 4)
        todo = todo[todo.id.isin(unsolved)]
    stats["train_solved"] = len(rows)
    stats["train_total"] = len(train_part)

    # teacher accuracy on val (reference only; val programs are NOT saved)
    res = solve(backend, val, 1, 0.0)
    stats["teacher_val_acc_greedy"] = round(sum(a[0] == g for (_, a), g in zip(res, val.answer)) / len(val), 4)
    return rows, stats


def make_synthetic(backend, train_part, all_statements, per_skill, requests, m, n_solve, seed=0):
    rnd = random.Random(seed)
    convs, meta = [], []
    for skill, g in train_part.groupby("skill"):
        title = g.skill_title.iloc[0]
        st = g.statement.tolist()
        for _ in range(requests):
            ex = rnd.sample(st, min(4, len(st)))
            examples = "\n".join(f"{i + 1}. {e}" for i, e in enumerate(ex))
            convs.append([{"role": "user", "content": GEN_PROMPT.format(title=title, examples=examples, m=m)}])
            meta.append((skill, title))
    outs = backend.generate(convs, n=1, temperature=1.0, max_tokens=1200, seed=seed)
    known = {norm(s) for s in all_statements}
    seen, cand = set(), []
    for (skill, title), o in zip(meta, outs):
        for line in o[0].splitlines():
            mm = re.match(r"^\s*\d+[.)]\s+(.*\S)\s*$", line.replace("**", ""))
            if not mm:
                continue
            q = mm.group(1).strip()
            k = norm(q)
            if not (10 <= len(q) <= 300) or not re.search(r"\d", q) or k in known or k in seen:
                continue
            seen.add(k)
            cand.append({"skill": skill, "skill_title": title, "statement": q})
    cand = pd.DataFrame(cand)
    print(f"[synthetic] {len(cand)} unique candidate problems", flush=True)
    if cand.empty:
        return [], {"synthetic_candidates": 0, "synthetic_kept": 0}
    # cap per skill before solving (saves time)
    cand = (cand.sample(frac=1.0, random_state=seed).groupby("skill").head(int(per_skill * 1.3))
            .reset_index(drop=True))
    res = solve(backend, cand, n_solve, 0.7, seed=seed + 1)
    rows = []
    for i, (r, (cs, ans)) in enumerate(zip(cand.to_dict("records"), res)):
        cnt = Counter(a for a in ans if a)
        if not cnt:
            continue
        a, c = cnt.most_common(1)[0]
        if c < max(2, int(0.8 * n_solve)):
            continue
        good = []
        for code, aa in zip(cs, ans):
            if aa == a and code.strip() not in good:
                good.append(code.strip())
        rows.append({"id": f"syn{i:05d}", "source": "synthetic", **r, "answer": a, "codes": good[:2],
                     "agree": round(c / n_solve, 2)})
    df = pd.DataFrame(rows)
    if df.empty:
        return [], {"synthetic_candidates": int(len(cand)), "synthetic_kept": 0}
    df = df.groupby("skill").head(per_skill).reset_index(drop=True)
    return df.to_dict("records"), {"synthetic_candidates": int(len(cand)), "synthetic_kept": int(len(df))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=TEACHER)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--per-skill", type=int, default=120)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--n-solve", type=int, default=5)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    from .llm import load_backend
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_part, val, test, _ = load_splits()
    if args.limit:
        train_part, val = train_part.head(args.limit), val.head(args.limit)
    backend = load_backend(args.model, args.backend, thinking=False)

    t = time.time()
    rows, stats = distill_train(backend, train_part, val, args.n)
    with open(out / "teacher_train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[teacher]", stats, f"{time.time() - t:.0f}s", flush=True)

    t = time.time()
    all_st = pd.concat([train_part.statement, val.statement, test.statement])
    syn, s2 = make_synthetic(backend, train_part, all_st, args.per_skill, args.requests, args.m, args.n_solve)
    stats.update(s2)
    with open(out / "synthetic.jsonl", "w", encoding="utf-8") as f:
        for r in syn:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["teacher_model"] = args.model
    json.dump(stats, open(out / "teacher_stats.json", "w"), indent=1)
    print("[synthetic]", s2, f"{time.time() - t:.0f}s", flush=True)

    if args.push:
        from .hub import push_folder
        push_folder(str(out), DATA_REPO, repo_type="dataset", private=True, message="teacher + synthetic data")


if __name__ == "__main__":
    main()
