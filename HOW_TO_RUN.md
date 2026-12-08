# How to run

All experiments use the fixed validation split `splits/val_ids.csv` (306 problems, 20% of `train.csv`
stratified by skill, seed 42). Every notebook clones this repo, so set `REPO_URL` in its first code cell.

| notebook | Kaggle settings | time | output |
|---|---|---|---|
| `00_eda` | CPU, Internet on | 1 min | data overview, format check |
| `01_teacher_data` | GPU T4 x2, Internet on, secret `HF_TOKEN` | ~1 h | Qwen3-8B programs + synthetic problems -> private HF dataset |
| `02_prompting` | GPU T4 x2, Internet on, `HF_TOKEN` | ~2 h | 7 strategies x 2 base models on validation, best one on test |
| `03_finetune` | GPU T4 x2, Internet on, `HF_TOKEN` | ~3 h | LoRA SFT (A: distillation, B: + synthetic), evaluation, test, HF upload |

Run `01` first; `02` and `03` need its data. Each notebook needs the competition data as input
and a Kaggle secret `HF_TOKEN` (Hugging Face token with write access; the Gemma licence accepted).

## Code (`src/`)
* `data.py` – loading, fixed split, same-skill few-shot examples
* `prompts.py` – prompting strategies (direct, CoT, few-shot, program-of-thought)
* `llm.py` – vLLM / transformers backends (Gemma 3 in float32 on the T4: fp16 overflows, no bf16)
* `executor.py` – runs the model's Python program in a subprocess with a timeout; `round` = school rounding
* `answers.py` – parsing and canonical answer format, majority vote
* `infer.py` – runs strategies on val/test, writes predictions, metrics and submissions
* `teacher.py` – teacher distillation data and synthetic problems (Qwen3-8B, verified)
* `sft_data.py`, `train_sft.py` – SFT data and Unsloth LoRA training
* `evaluate.py` – per-skill accuracy, typical-error analysis; `model_card.py` – HF model card

## Final model inference
```
python -m src.infer --model Megajujun228/MamayLM-4B-ukr-math-pot --tag final --runs test:pot:8 --out results/final
```
(greedy: `test:pot:1`). Writes `results/final/submission__final__test__pot__n8.csv`.
