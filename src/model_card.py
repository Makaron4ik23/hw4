"""Model card (README.md) for the published adapter / merged model, filled from saved run results."""
from __future__ import annotations

from .config import ADAPTER_REPO, MERGED_REPO, TEACHER
from .prompts import POT

TEMPLATE = """---
base_model: {base}
library_name: peft
language: [uk]
license: gemma
tags: [math, ukrainian, lora, unsloth, program-of-thought, ucu-ai-2026]
pipeline_tag: text-generation
---

# {name}

LoRA adapter for **{base}** that solves grade-5 math word problems in Ukrainian by
writing a short Python program (program-of-thought). The program is executed and the
value of `answer` is the prediction. Made for HW4 of the UCU AI 2026 course
(Kaggle: *Ukrainian School Math with Small LLMs*).

* Adapter: [{adapter}](https://huggingface.co/{adapter})
* Merged weights (for vLLM): [{merged}](https://huggingface.co/{merged})

## Training data
* **Distillation from {teacher}** (open model, non-thinking mode). For every problem of the
  course `train.csv` except the fixed validation split ({n_val} problems), the teacher wrote
  PoT programs (4 samples, temperature 0.7, a retry with 8 samples for unsolved problems).
  Every program was executed; only programs whose result equals the gold answer were kept
  (at most 2 different programs per problem). Problems solved: {train_solved}/{train_total}.
* **Synthetic problems{syn_used}.** The teacher was shown 4 random train problems of one skill and
  asked to write 10 new problems of the same type (16 requests per skill). Duplicates and any
  problem whose text matches a train/validation/test statement were removed. Each new problem was
  solved 5 times by the teacher with PoT; it was kept only if at least 4 of 5 executed programs
  gave the same answer. Kept: {syn_kept} problems.
* Training examples: {examples}.

## Training setup
Unsloth LoRA SFT on one T4 GPU (float16): r={r}, alpha={alpha}, dropout 0, all attention and MLP
projections of the language model, lr {lr} (cosine, 5% warmup), {epochs} epochs, effective batch {batch},
AdamW 8-bit, loss only on the model's answer. Train loss {loss:.4f}, training time {minutes} min.

## Results (fixed validation split from train.csv, {n_val} problems)
| Model | Accuracy |
|---|---|
{results}

## Usage
Prompt (one user turn, Gemma chat template):
```
{prompt}
```
Execute the returned code with `Fraction` available and with school rounding
(halves up) for `round`; read the variable `answer`. Code: the course repository.
"""


def write_card(path, base, info, teacher_stats, results: dict, n_val: int, synthetic_used: bool):
    res = "\n".join(f"| {k} | {100 * v:.1f}% |" for k, v in results.items())
    txt = TEMPLATE.format(
        base=base, name=ADAPTER_REPO.split("/")[-1], adapter=ADAPTER_REPO, merged=MERGED_REPO,
        teacher=teacher_stats.get("teacher_model", TEACHER), n_val=n_val,
        train_solved=teacher_stats.get("train_solved", "?"), train_total=teacher_stats.get("train_total", "?"),
        syn_used="" if synthetic_used else " (made, but NOT used by this adapter)",
        syn_kept=teacher_stats.get("synthetic_kept", "?"), examples=info["examples"], r=info["lora_r"],
        alpha=info["lora_alpha"], lr=info["lr"], epochs=info["epochs"], batch=info["batch"],
        loss=info["train_loss"], minutes=info["train_time_min"], results=res,
        prompt=POT.format(q="<задача>"))
    open(path, "w", encoding="utf-8").write(txt)
    return txt
