#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""
E10 -- KV-cache handover, measured on a real language model.

WHY THIS EXISTS
---------------
The review's M1 is correct: the paper's title and Table II talk about small and
large models, but no model is ever run.  This script closes that gap with the
measurement the criterion actually needs, and nothing more:

  s_kappa : bytes of KV cache for a context of L tokens
  t_re    : wall time to rebuild that cache by re-prefilling the same context
  R*      : s_kappa / t_re, the rate at which carrying and rebuilding tie

It also settles the reviewer's M4 objection empirically.  Rebuilding a KV cache
needs the tokens, so the two routes are serial, not parallel.  But the upstream
payload is the token sequence (4 bytes/token), which is ~1e-5 of the KV bytes,
so the serialisation costs almost nothing:

    carry  KV      : t = kv_bits / R
    send tokens    : t = tok_bits / R + t_re
    the latter wins iff  R > (kv_bits - tok_bits) / t_re

Measured here, that threshold is indistinguishable from kv_bits / t_re.  So the
max-vs-sum distinction matters for the *model*, but not for the *number* on this
route -- which is exactly the dependency-DAG point, made quantitative.

Evidence grade: measured, on one consumer GPU, for one model family.  It is not
a benchmark of edge serving systems.
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def kv_bytes_analytic(cfg, n_tokens, dtype_bytes):
    layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim",
                       cfg.hidden_size // cfg.num_attention_heads)
    return 2 * layers * kv_heads * head_dim * n_tokens * dtype_bytes


def kv_bytes_measured(past):
    """Sum every tensor in the cache object, whatever the API calls it."""
    total = 0
    if past is None:
        return 0
    if hasattr(past, "key_cache"):                 # DynamicCache
        for t in list(past.key_cache) + list(past.value_cache):
            total += t.numel() * t.element_size()
        return total
    for layer in past:                             # legacy tuple-of-tuples
        for t in layer:
            total += t.numel() * t.element_size()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lengths", default="512,1024,2048,4096")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "out"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
    ).to(args.device).eval()
    cfg = model.config
    dtype_bytes = 2 if args.device == "cuda" else 4

    print(f"model   : {os.path.basename(args.model)}")
    print(f"params  : {sum(p.numel() for p in model.parameters())/1e9:.2f} B")
    print(f"layers  : {cfg.num_hidden_layers}  kv_heads: "
          f"{getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)}")
    print(f"device  : {args.device} ({torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU'})")

    base = "The agent observes traffic, updates its belief, and chooses a leg. "
    rows = []
    for L in [int(x) for x in args.lengths.split(",")]:
        text = (base * (L // 8 + 2))[: max(1, L * 4)]
        ids = tok(text, return_tensors="pt").input_ids[:, :L]
        n = ids.shape[1]
        ids = ids.to(args.device)

        # ---- KV bytes: one cached forward ------------------------------
        with torch.no_grad():
            out = model(ids, use_cache=True)
        kv_m = kv_bytes_measured(out.past_key_values)
        kv_a = kv_bytes_analytic(cfg, n, dtype_bytes)
        del out

        # ---- rebuild time: a fresh prefill, no cache -------------------
        times = []
        for _ in range(args.repeats):
            if args.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(ids, use_cache=False)
            if args.device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        t_re = sorted(times)[len(times) // 2]

        kv_bits = kv_m * 8
        tok_bits = n * 32                     # int32 token ids on the wire
        r_star = kv_bits / t_re / 1e6         # Mbps
        r_star_serial = max(kv_bits - tok_bits, 1) / t_re / 1e6

        rows.append(dict(tokens=n, kv_bytes=kv_m, kv_bytes_analytic=kv_a,
                         t_re_s=t_re, R_star_mbps=r_star,
                         R_star_serial_mbps=r_star_serial,
                         token_overhead_pct=100.0 * tok_bits / kv_bits))
        print(f"  L={n:5d}  KV={kv_m/2**20:7.2f} MiB (analytic {kv_a/2**20:7.2f})"
              f"  t_re={t_re*1000:7.1f} ms  R*={r_star:7.1f} Mbps"
              f"  token payload={100*tok_bits/kv_bits:.4f}%")

    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(args.model.rstrip("/\\"))
    import csv
    path = os.path.join(args.out, f"kv_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
