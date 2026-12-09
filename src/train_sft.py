"""LoRA SFT with Unsloth (handles Gemma 3 in float16 on a T4).

  python -m src.train_sft --base INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 \
      --data sft_train.jsonl --adapter /kaggle/working/adapter_A --merged /tmp/merged_A

Trains only on the model's answer (the program), not on the prompt.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # Unsloth trains on one GPU

import argparse
import json
import shutil
import time
from pathlib import Path

AUX_FILES = ["preprocessor_config.json", "processor_config.json", "chat_template.json", "chat_template.jinja",
             "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
             "added_tokens.json", "generation_config.json"]


def ensure_aux_files(folder: str, base: str):
    """Copy tokenizer/processor files from the base model if the merged folder lacks them (vLLM needs them)."""
    from huggingface_hub import hf_hub_download
    for f in AUX_FILES:
        if not Path(folder, f).exists():
            try:
                p = hf_hub_download(base, f, token=os.environ.get("HF_TOKEN"))
                shutil.copy(p, Path(folder, f))
                print("[aux] copied", f)
            except Exception:
                pass


def merge_from_hub(args) -> bool:
    """If the adapter was already trained (and backed up on the Hub), download it and only merge."""
    try:
        from huggingface_hub import snapshot_download
        local = snapshot_download(args.resume_hub, token=os.environ.get("HF_TOKEN"), local_dir=args.adapter)
        if not Path(local, "adapter_config.json").exists() or not Path(local, "train_info.json").exists():
            return False
    except Exception as e:
        print(f"[resume] {args.resume_hub} not available ({type(e).__name__}): training from scratch", flush=True)
        return False
    print(f"[resume] found trained adapter {args.resume_hub}: skipping training", flush=True)
    if not args.merged:
        return True
    try:
        from unsloth import FastModel
        model, tokenizer = FastModel.from_pretrained(model_name=str(local), max_seq_length=args.max_seq,
                                                     load_in_4bit=False, token=os.environ.get("HF_TOKEN"))
        model.save_pretrained_merged(args.merged, tokenizer)
        ensure_aux_files(args.merged, args.base)
        print("[merged] saved to", args.merged, flush=True)
        return True
    except Exception as e:
        print(f"[resume] merge failed ({type(e).__name__}: {str(e)[:200]}): training from scratch", flush=True)
        shutil.rmtree(args.merged, ignore_errors=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume-hub", default=None, help="HF repo with an already trained adapter: merge it, skip training")
    args = ap.parse_args()

    if args.resume_hub and os.environ.get("LLM_BACKEND") != "dummy" and merge_from_hub(args):
        return

    if os.environ.get("LLM_BACKEND") == "dummy":  # CPU pipeline test: no training
        rows = sum(1 for _ in open(args.data, encoding="utf-8"))
        Path(args.adapter).mkdir(parents=True, exist_ok=True)
        info = {"base": args.base, "examples": rows, "epochs": args.epochs, "lr": args.lr, "lora_r": args.r,
                "lora_alpha": 2 * args.r, "batch": args.bs * args.ga, "max_seq": args.max_seq,
                "load_in_4bit": args.load_4bit, "train_loss": 0.1, "train_time_min": 0.0,
                "log": [{"step": i * 10, "loss": 1 / (i + 1)} for i in range(10)]}
        json.dump(info, open(Path(args.adapter) / "train_info.json", "w"), indent=1)
        if args.merged:
            Path(args.merged).mkdir(parents=True, exist_ok=True)
        print("[dry run] skipped training")
        return

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    t0 = time.time()
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_seq, load_in_4bit=args.load_4bit,
        load_in_8bit=False, full_finetuning=False, token=os.environ.get("HF_TOKEN"))
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=args.r, lora_alpha=2 * args.r, lora_dropout=0, bias="none", random_state=3407)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False).removeprefix("<bos>") for r in rows]
    print("example:\n" + texts[0], flush=True)
    ds = Dataset.from_dict({"text": texts})

    cfg = SFTConfig(dataset_text_field="text", per_device_train_batch_size=args.bs,
                    gradient_accumulation_steps=args.ga, warmup_ratio=0.05, num_train_epochs=args.epochs,
                    learning_rate=args.lr, logging_steps=10, optim="adamw_8bit", weight_decay=0.01,
                    lr_scheduler_type="cosine", seed=3407, report_to="none",
                    output_dir="/tmp/sft_ckpt", save_strategy="no", dataset_num_proc=2)
    try:
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=cfg)
    except TypeError:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    out = trainer.train()
    train_time = time.time() - t0
    print(out, flush=True)

    Path(args.adapter).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.adapter)
    tokenizer.save_pretrained(args.adapter)
    info = {"base": args.base, "examples": len(rows), "epochs": args.epochs, "lr": args.lr, "lora_r": args.r,
            "lora_alpha": 2 * args.r, "batch": args.bs * args.ga, "max_seq": args.max_seq,
            "load_in_4bit": args.load_4bit, "train_loss": float(out.training_loss),
            "train_time_min": round(train_time / 60, 1), "log": trainer.state.log_history}
    json.dump(info, open(Path(args.adapter) / "train_info.json", "w"), indent=1)

    if args.merged:
        model.save_pretrained_merged(args.merged, tokenizer)
        ensure_aux_files(args.merged, args.base)
        print("[merged] saved to", args.merged, flush=True)


if __name__ == "__main__":
    main()
