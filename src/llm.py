"""Generation backends with one interface:

    backend.generate(list_of_messages, n=1, temperature=0.0, max_tokens=512) -> list[list[str]]

* vllm  - fast batched inference (default). Gemma 3 is unstable in float16, and the T4
          has no bfloat16, so on a T4 Gemma runs in float32 split over both GPUs
          (tensor_parallel_size=2).
* hf    - plain transformers fallback (same dtype logic, device_map="auto").
* dummy - fake model for testing the pipeline on CPU.
"""
from __future__ import annotations

import os
import re
import time

# vLLM workers must be spawned (CUDA may already be initialised in the parent process)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation


def _bf16_ok() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    except Exception:
        return False


def pick_dtype(model: str) -> str:
    if os.environ.get("LLM_DTYPE"):
        return os.environ["LLM_DTYPE"]
    if _bf16_ok():
        return "bfloat16"
    name = model.lower()
    if "gemma" in name or "mamay" in name or _is_gemma_dir(model):
        return "float32"  # fp16 overflows in Gemma 3
    return "float16"


def _is_gemma_dir(model: str) -> bool:
    cfg = os.path.join(model, "config.json")
    if os.path.exists(cfg):
        return "gemma" in open(cfg, encoding="utf-8").read().lower()
    return False


def _is_multimodal(model: str) -> bool:
    try:
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(model).model_type == "gemma3"  # Gemma3ForConditionalGeneration
    except Exception as e:
        print("[config]", repr(e)[:200], flush=True)
        return False


def _render(tok, messages: list, thinking: bool | None) -> list:
    kw = {}
    if thinking is not None:
        kw["enable_thinking"] = thinking
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # the template already contains <bos>; do not let the tokenizer add another one
    return tok(text, add_special_tokens=False)["input_ids"]


class VLLMBackend:
    def __init__(self, model: str, max_model_len: int = 4096, gpu_mem: float = 0.90,
                 tp: int | None = None, thinking: bool | None = None, seed: int = 0):
        import torch
        from vllm import LLM
        self.thinking = thinking
        self.dtype = pick_dtype(model)
        n_gpu = torch.cuda.device_count()
        if tp is None:
            tp = int(os.environ.get("LLM_TP", 0)) or (n_gpu if self.dtype == "float32" else 1)
            if self.dtype != "float32" and n_gpu > 1 and "8b" in model.lower():
                tp = n_gpu
        kw = dict(model=model, dtype=self.dtype, tensor_parallel_size=tp, max_model_len=max_model_len,
                  gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=seed)
        if os.environ.get("LLM_ENFORCE_EAGER") == "1":
            kw["enforce_eager"] = True
        if _is_multimodal(model):
            kw["limit_mm_per_prompt"] = {"image": 0}  # text only: no memory for the vision tower
        print(f"[vllm] {model} dtype={self.dtype} tp={tp}", flush=True)
        t = time.time()
        self.llm = LLM(**kw)
        print(f"[vllm] loaded in {time.time() - t:.0f}s", flush=True)
        self.tok = self.llm.get_tokenizer()

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                            max_tokens=max_tokens, seed=seed if temperature > 0 else None)
        prompts = [{"prompt_token_ids": _render(self.tok, m, self.thinking)} for m in convs]
        outs = self.llm.generate(prompts, sp, use_tqdm=True)
        return [[o.text for o in out.outputs] for out in outs]


class HFBackend:
    """transformers generate(), batched by a token budget so the float32 KV cache fits on 2 x T4."""

    def __init__(self, model: str, thinking: bool | None = None, **_):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.thinking = thinking
        self.max_batch = int(os.environ.get("HF_BATCH", 48))
        self.budget = int(os.environ.get("HF_TOKEN_BUDGET", 16000))  # prompt+new tokens per batch
        dt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[pick_dtype(model)]
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        cfg = AutoConfig.from_pretrained(model)
        if cfg.model_type == "gemma3":
            from transformers import Gemma3ForConditionalGeneration as cls
        else:
            cls = AutoModelForCausalLM
        n_gpu = torch.cuda.device_count()
        kw = {}
        if n_gpu:
            # "balanced": half of the layers on each T4 ("auto" fills GPU 0 first and leaves it no room)
            kw["device_map"] = "balanced"
        print(f"[hf] {model} dtype={dt} gpus={n_gpu}", flush=True)
        t = time.time()
        try:
            self.model = cls.from_pretrained(model, dtype=dt, attn_implementation="sdpa", **kw).eval()
        except TypeError:
            self.model = cls.from_pretrained(model, torch_dtype=dt, attn_implementation="sdpa", **kw).eval()
        print(f"[hf] loaded in {time.time() - t:.0f}s", flush=True)
        # stop at <end_of_turn> as well (a fine-tuned config may list only <eos>)
        eos = {self.tok.eos_token_id}
        for t_ in ("<end_of_turn>", "<|im_end|>"):
            i = self.tok.convert_tokens_to_ids(t_)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos = sorted(e for e in eos if e is not None)

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        import torch
        torch.manual_seed(seed)
        ids = [_render(self.tok, m, self.thinking) for m in convs]
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[0]
        dev = next(self.model.parameters()).device
        batches, b = [], 0
        while b < len(order):
            L = len(ids[order[b]])  # longest prompt of this batch (sorted)
            size = max(1, min(self.max_batch // n, self.budget // ((L + max_tokens) * n)))
            batches.append(order[b:b + size])
            b += size
        res = [None] * len(ids)
        t0 = time.time()
        for k, idx in enumerate(batches):
            self._run_batch(ids, idx, res, n, temperature, max_tokens, pad, dev)
            if k % 10 == 0 or k == len(batches) - 1:
                done = sum(len(x) for x in batches[:k + 1])
                print(f"[hf] {done}/{len(order)} prompts, {time.time() - t0:.0f}s", flush=True)
        return res

    def _run_batch(self, ids, idx, res, n, temperature, max_tokens, pad, dev):
        import torch
        L = max(len(ids[i]) for i in idx)
        inp = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            inp[r, L - len(ids[i]):] = torch.tensor(ids[i])
            att[r, L - len(ids[i]):] = 1
        gen = dict(max_new_tokens=max_tokens, num_return_sequences=n, pad_token_id=pad, eos_token_id=self.eos)
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
        else:
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        oom = False
        try:
            with torch.no_grad():
                out = self.model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev), **gen)
        except torch.cuda.OutOfMemoryError:
            oom = True  # retry outside the except block, so the failed attempt's tensors can be freed
        if oom:
            import gc
            inp = att = None
            gc.collect()
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise RuntimeError("CUDA OOM even with batch size 1")
            print(f"[hf] OOM with batch {len(idx)}, splitting", flush=True)
            h = len(idx) // 2
            self._run_batch(ids, idx[:h], res, n, temperature, max_tokens, pad, dev)
            self._run_batch(ids, idx[h:], res, n, temperature, max_tokens, pad, dev)
            return
        texts = self.tok.batch_decode(out[:, L:], skip_special_tokens=True)
        for r, i in enumerate(idx):
            res[i] = texts[r * n:(r + 1) * n]


class DummyBackend:
    """Fake model for CPU tests: 'solves' by adding the numbers in the problem."""

    def __init__(self, model: str = "dummy", **_):
        self.tok = None

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        import random
        rnd = random.Random(seed)
        res = []
        for m in convs:
            q = m[-1]["content"]
            if "Склади" in q:  # synthetic problem generation request
                ex = re.findall(r"^\d+\. (.*)$", q, re.M)[:4]
                res.append(["\n".join(f"{i + 1}. {re.sub(r'\d+', lambda x: str(int(x.group()) + rnd.randint(1, 9)), e)}"
                                       for i, e in enumerate(ex))] * n)
                continue
            q = q.split("Задача:")[-1]
            nums = [int(x) for x in re.findall(r"\d+", q)][:3] or [0]
            outs = []
            for _ in range(n):
                v = sum(nums) + (rnd.choice([0, 0, 1]) if temperature > 0 else 0)
                if "python" in m[-1]["content"].lower():
                    outs.append(f"```python\n# сума чисел\nanswer = {' + '.join(map(str, nums))} + {v - sum(nums)}\n```")
                else:
                    outs.append(f"Міркую...\nВідповідь: {v}")
            res.append(outs)
        return res


def load_backend(model: str, backend: str | None = None, **kw):
    backend = backend or os.environ.get("LLM_BACKEND", "vllm")
    if backend == "dummy" or model == "dummy":
        return DummyBackend(model)
    if backend == "hf":
        return HFBackend(model, **kw)
    if pick_dtype(model) == "float32":
        # vLLM's attention kernels need more shared memory than a T4 has in float32,
        # so Gemma 3 on a T4 runs with plain transformers
        print("[backend] float32 model -> transformers backend", flush=True)
        return HFBackend(model, **kw)
    return VLLMBackend(model, **kw)
