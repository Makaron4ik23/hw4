"""Build SFT conversations (zero-shot PoT prompt -> verified teacher program)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .data import load_splits
from .prompts import build_messages, code_block, spurious_round


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def build(teacher_train: str, synthetic: str | None, out: str, max_codes: int = 2, seed: int = 0,
          max_synthetic: int | None = None) -> dict:
    _, val, test, _ = load_splits()
    banned = set(val.id) | set(test.id)
    banned_st = {s.strip().lower() for s in list(val.statement) + list(test.statement)}
    rows = read_jsonl(teacher_train)
    if synthetic:
        syn = read_jsonl(synthetic)
        random.Random(seed).shuffle(syn)
        rows += syn
    convs, counts = [], {"train": 0, "synthetic": 0, "dropped_round": 0}
    for r in rows:
        assert r["id"] not in banned, "validation/test row in training data"
        if r["statement"].strip().lower() in banned_st:
            continue
        codes = [c for c in r["codes"] if not spurious_round(c, r["statement"])]
        if len(codes) < len(r["codes"]):
            counts["dropped_round"] += len(r["codes"]) - len(codes)
        if r["source"] == "synthetic" and len(codes) < len(r["codes"]):
            continue  # its answer itself may come from wrong rounding
        if r["source"] == "synthetic" and max_synthetic is not None and counts["synthetic"] >= max_synthetic:
            continue
        for code in codes[:max_codes if r["source"] == "train" else 1]:
            msgs = build_messages("pot", r["statement"])
            msgs.append({"role": "assistant", "content": code_block(code)})
            convs.append({"id": r["id"], "skill": r["skill"], "source": r["source"], "messages": msgs})
            counts[r["source"]] += 1
    random.Random(seed).shuffle(convs)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    counts["total"] = len(convs)
    print(f"[sft_data] {out}: {counts}")
    return counts


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-train", required=True)
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a.teacher_train, a.synthetic, a.out)
