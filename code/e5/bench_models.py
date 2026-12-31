#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quick CPU inference benchmark for Qwen2.5 0.5B/1.5B/7B."""

import argparse
import gc
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--prompt", default="You are an IoT maritime agent. Answer with one word: is the vessel on a collision course? Yes or No.")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--threads", type=int, default=128)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print("torch", torch.__version__, "threads", torch.get_num_threads(), flush=True)
    for path in [p.strip() for p in args.models.split(",") if p.strip()]:
        name = os.path.basename(path)
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, local_files_only=True)
        model.eval()
        print(f"load {time.time()-t0:.1f}s", flush=True)
        ids = tok(args.prompt, return_tensors="pt").input_ids
        print("prompt_tokens", ids.shape[1], flush=True)
        with torch.inference_mode():
            t0 = time.time()
            out = model(ids, use_cache=True)
            t1 = time.time()
            gen = model.generate(
                ids, max_new_tokens=args.max_new, do_sample=False,
                pad_token_id=tok.eos_token_id)
            t2 = time.time()
        print(f"prefill {t1-t0:.2f}s  generate {args.max_new} tok {t2-t1:.2f}s", flush=True)
        print("reply:", tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True), flush=True)
        del model, out, gen, ids
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
