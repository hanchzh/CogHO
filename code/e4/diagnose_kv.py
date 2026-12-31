#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Why do kv_bytes and kv_bytes_analytic disagree?  Prints everything needed
to tell the five candidate causes apart."""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "./qwen7b"
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if dev == "cuda" else torch.float32,
    ).to(dev).eval()
    cfg = model.config

    print("torch        :", torch.__version__)
    import transformers
    print("transformers :", transformers.__version__)
    print("device       :", dev)
    print("model_type   :", getattr(cfg, "model_type", "?"))
    print("layers       :", cfg.num_hidden_layers)
    print("attn heads   :", cfg.num_attention_heads)
    print("kv heads     :", getattr(cfg, "num_key_value_heads", "? (defaults to attn heads)"))
    print("hidden size  :", cfg.hidden_size)
    print("head_dim cfg :", getattr(cfg, "head_dim", "(not set)"))
    print("sliding win  :", getattr(cfg, "sliding_window", "(none)"))
    print("max_pos      :", getattr(cfg, "max_position_embeddings", "?"))
    print("model dtype  :", next(model.parameters()).dtype)

    text = "The agent observes traffic and chooses a leg. " * 200
    ids = tok(text, return_tensors="pt").input_ids[:, :L].to(dev)
    n = ids.shape[1]

    with torch.no_grad():
        out = model(ids, use_cache=True)
    past = out.past_key_values

    print("\ncache object :", type(past).__name__)
    print("has key_cache:", hasattr(past, "key_cache"))
    print("has layers   :", hasattr(past, "layers"))
    try:
        print("len()        :", len(past))
    except Exception:
        print("len()        : (not sized)")

    # find the first tensor and report its shape
    first = None
    try:
        if hasattr(past, "key_cache"):
            first = past.key_cache[0]
        elif hasattr(past, "layers"):
            lay = past.layers[0]
            first = getattr(lay, "keys", None) or getattr(lay, "key_cache", None)
        else:
            first = past[0][0]
    except Exception as e:
        print("could not reach a tensor:", e)
    if first is not None:
        print("tensor 0     : shape", tuple(first.shape),
              "dtype", first.dtype, "numel", first.numel())
        print("expected     : (1, %s, %d, %s)" % (
            getattr(cfg, "num_key_value_heads", cfg.num_attention_heads), n,
            getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)))

    def measured(p):
        tot = 0
        if hasattr(p, "key_cache"):
            for t in list(p.key_cache) + list(p.value_cache):
                tot += t.numel() * t.element_size()
            return tot
        for layer in p:
            for t in layer:
                tot += t.numel() * t.element_size()
        return tot

    m = measured(past)
    lay = cfg.num_hidden_layers
    kvh = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    dt = 2 if dev == "cuda" else 4
    a = 2 * lay * kvh * hd * n * dt
    print("\nmeasured :", m)
    print("analytic :", a)
    print("ratio    : %.4f" % (m / a if a else float("nan")))
    print("\nratio ~1          -> both fine (mismatch was transient)")
    print("ratio ~0          -> cache API not read (cause 1)")
    print("ratio ~0.5 or 0.25-> dtype/quantisation (cause 2 or 5)")
    print("ratio <1, falls with L -> sliding window (cause 3)")
    print("ratio ~1/TP       -> tensor parallel (cause 4)")


if __name__ == "__main__":
    main()
