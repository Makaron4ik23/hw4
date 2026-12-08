"""Project-wide names. Change HF_USER if you fork this repo."""
import os

HF_USER = os.environ.get("HF_USER", "Megajujun228")

GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
TEACHER = os.environ.get("TEACHER_MODEL", "Qwen/Qwen3-8B")

DATA_REPO = f"{HF_USER}/hw4-ukr-math-pot-data"          # teacher + synthetic data (private dataset)
ADAPTER_REPO = f"{HF_USER}/MamayLM-4B-ukr-math-pot-lora"  # published LoRA adapter (public)
MERGED_REPO = f"{HF_USER}/MamayLM-4B-ukr-math-pot"        # merged weights for vLLM (public)

TEACHER_FILES = ["teacher_train.jsonl", "synthetic.jsonl", "teacher_stats.json"]
