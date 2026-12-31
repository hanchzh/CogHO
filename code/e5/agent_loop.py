#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal small+large LLM agent loop on real AIS-derived tasks.

The local agent calls one tool, then a handover event occurs.  The answering
agent may see the tool result ("full") or not ("none").  We compare a 1.5B
local model with a 7B remote model and measure state sizes, KV cache, latency
and task success.  Tool selection is always done by the small model, so the
large-model conditions are a genuine small-local + large-remote collaboration.
"""

import argparse
import csv
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


TOOLS = {
    "collision_tool": "Return the highest-risk contact: its CPA (nm), time to CPA (min), and relative bearing (deg).",
    "route_tool": "Return costs and feasibility of route A and route B.",
    "assistance_tool": "Return the vessel's fuel reserve in hours.",
    "search_tool": "Return posterior probabilities over sectors N/E/S/W.",
}


def load_model(path, threads):
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    return tok, model


def chat_prompt(tok, system, user):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


def generate(model, tok, prompt, max_new=24, measure_kv=False):
    inputs = tok(prompt, return_tensors="pt")
    n_prompt = int(inputs.input_ids.shape[1])
    kv_bytes = None
    prefill_s = None
    with torch.inference_mode():
        if measure_kv:
            t0 = time.perf_counter()
            out = model(**inputs, use_cache=True)
            prefill_s = time.perf_counter() - t0
            kv_bytes = 0
            past = out.past_key_values
            # transformers 4.44 uses DynamicCache with key_cache/value_cache;
            # older tuple-of-tuples is handled as a fallback.
            if hasattr(past, "key_cache"):
                for t in list(past.key_cache) + list(past.value_cache):
                    kv_bytes += int(t.numel() * t.element_size())
            else:
                for layer in past:
                    for t in layer:
                        kv_bytes += int(t.numel() * t.element_size())
            del out, past
        t0 = time.perf_counter()
        out = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        gen_s = time.perf_counter() - t0
    new = out[0, n_prompt:]
    text = tok.decode(new, skip_special_tokens=True)
    return {
        "text": text,
        "prompt_tokens": n_prompt,
        "new_tokens": int(new.shape[0]),
        "gen_s": gen_s,
        "prefill_s": prefill_s,
        "kv_bytes": kv_bytes,
    }


def parse_json(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    try:
        return json.loads(text)
    except Exception:
        pass
    # first balanced-ish object
    a = text.find("{")
    b = text.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(text[a:b + 1])
        except Exception:
            pass
    return None


def tool_choice(tok, model, ep):
    system = ("You are the local maritime IoT agent. Choose exactly one tool. "
              "Do not answer the question; output only a JSON object.")
    tools = "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
    user = (f"Task: {ep['query']}\n\nAvailable tools:\n{tools}\n\n"
            'Reply exactly: {"tool": "<tool_name>"}')
    prompt = chat_prompt(tok, system, user)
    r = generate(model, tok, prompt, max_new=16)
    obj = parse_json(r["text"]) or {}
    chosen = obj.get("tool")
    if not chosen:
        for name in TOOLS:
            if name in r["text"]:
                chosen = name
                break
    r["chosen"] = chosen
    r["correct"] = (chosen == ep["tool"])
    return r


def answer_prompt(ep, include_state):
    if include_state:
        state = {"tool": ep["tool"], "result": ep["tool_result"]}
        note = ("The local agent called the tool below before handover. Use this "
                "state to answer; no tool is reachable now.\n"
                "State: " + json.dumps(state, ensure_ascii=False))
    else:
        note = ("No prior state is available after handover. The tool is not "
                "reachable. If the answer depends on the missing tool result, "
                "do not fabricate it: use null for string/numeric fields and "
                "false for boolean fields.")
    return (f"Task: {ep['query']}\n\n{note}\n\n"
            f"Required JSON format: {ep.get('format_hint', ep['answer_schema'])}\n"
            "Reply with only one JSON object.")


def score_answer(ep, obj):
    gt = ep["ground_truth"]
    if not isinstance(obj, dict):
        return False, False, "parse_failed"
    task = ep["task"]
    if task == "collision":
        ok = (str(obj.get("contact")) == str(gt["contact"])
              and str(obj.get("action")) == gt["action"])
        return ok, ok, "contact+action"
    if task == "route":
        route_ok = str(obj.get("route")).upper() == gt["route"]
        try:
            cost_ok = abs(float(obj.get("cost")) - float(gt["cost"])) <= 0.1
        except Exception:
            cost_ok = False
        return route_ok and cost_ok, route_ok, "route/cost"
    if task == "assistance":
        if "assistance" not in obj:
            return False, False, "assistance"
        v = obj.get("assistance")
        if isinstance(v, str):
            v = v.strip().lower() in ("true", "yes", "1")
        ok = bool(v) == bool(gt["assistance"])
        return ok, ok, "assistance"
    if task == "search":
        ok = str(obj.get("sector")).upper() == gt["sector"]
        return ok, ok, "sector"
    return False, False, "unknown_task"


def run(args):
    data = json.load(open(args.episodes, encoding="utf-8"))
    eps = data["episodes"]
    if args.limit:
        eps = eps[:args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    print(f"[data] {len(eps)} episodes", flush=True)

    t0 = time.time()
    small_tok, small = load_model(args.small, args.threads)
    print(f"[small] loaded in {time.time()-t0:.1f}s", flush=True)
    large_tok = large = None
    if any(c.startswith("large") for c in conditions):
        t0 = time.time()
        large_tok, large = load_model(args.large, args.threads)
        print(f"[large] loaded in {time.time()-t0:.1f}s", flush=True)

    out_path = os.path.join(args.outdir, "agent_rows.jsonl")
    os.makedirs(args.outdir, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as fout:
        for i, ep in enumerate(eps):
            # the local small agent always performs the tool call
            t0 = time.time()
            tc = tool_choice(small_tok, small, ep)
            print(f"[{i+1}/{len(eps)}] {ep['episode_id']} tool={tc['chosen']} "
                  f"correct={tc['correct']} ({time.time()-t0:.1f}s)", flush=True)
            state = {"tool": ep["tool"], "result": ep["tool_result"]}
            state_bytes = len(json.dumps(state, ensure_ascii=False).encode())
            for cond in conditions:
                model_name, state_mode = cond.split("_", 1)
                include_state = (state_mode == "full")
                use_model = small if model_name == "small" else large
                use_tok = small_tok if model_name == "small" else large_tok
                system = ("You are a careful maritime decision agent. "
                          "Answer using the provided state when available. "
                          "When the state contains the requested fields, copy them "
                          "without recomputation. "
                          "Reply with a single JSON object and nothing else.")
                prompt = chat_prompt(use_tok, system, answer_prompt(ep, include_state))
                measure = (model_name == "small")
                r = generate(use_model, use_tok, prompt, max_new=args.max_new,
                             measure_kv=measure)
                obj = parse_json(r["text"])
                ok, primary_ok, field = score_answer(ep, obj)
                row = {
                    "episode_id": ep["episode_id"],
                    "scene_id": ep["scene_id"],
                    "task": ep["task"],
                    "condition": cond,
                    "model": model_name,
                    "state": state_mode,
                    "tool_chosen": tc["chosen"],
                    "tool_correct": tc["correct"],
                    "tool_choice_text": tc["text"],
                    "tool_choice_s": round(tc["gen_s"], 3),
                    "answer_raw": r["text"],
                    "answer_json": obj,
                    "correct": ok,
                    "primary_correct": primary_ok,
                    "score_field": field,
                    "prompt_tokens": r["prompt_tokens"],
                    "new_tokens": r["new_tokens"],
                    "gen_s": round(r["gen_s"], 3),
                    "prefill_s": (round(r["prefill_s"], 3)
                                  if r["prefill_s"] is not None else None),
                    "kv_bytes": r["kv_bytes"],
                    "memory_bytes": state_bytes,
                    "tool_result_bytes": len(json.dumps(ep["tool_result"]).encode()),
                    "ground_truth": ep["ground_truth"],
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                print(f"    {cond}: correct={ok} tok={r['prompt_tokens']}+{r['new_tokens']} "
                      f"gen={r['gen_s']:.1f}s kv={r['kv_bytes']}", flush=True)
    print(f"[done] wrote {out_path}", flush=True)


def summarize(args):
    rows = [json.loads(l) for l in open(os.path.join(args.outdir, "agent_rows.jsonl"),
                                       encoding="utf-8")]
    if not rows:
        return
    with open(os.path.join(args.outdir, "agent_summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "task", "n", "success", "primary_success",
                    "mean_prompt_tokens", "mean_new_tokens", "mean_gen_s",
                    "mean_kv_mb", "mean_memory_bytes"])
        keys = sorted({(r["condition"], r["task"]) for r in rows})
        for cond, task in keys:
            sub = [r for r in rows if r["condition"] == cond and r["task"] == task]
            w.writerow([
                cond, task, len(sub),
                sum(r["correct"] for r in sub) / len(sub),
                sum(r["primary_correct"] for r in sub) / len(sub),
                sum(r["prompt_tokens"] for r in sub) / len(sub),
                sum(r["new_tokens"] for r in sub) / len(sub),
                sum(r["gen_s"] for r in sub) / len(sub),
                (sum((r["kv_bytes"] or 0) for r in sub) / len(sub) / 2**20),
                sum(r["memory_bytes"] for r in sub) / len(sub),
            ])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--conditions", default="small_full,small_none,large_full,large_none")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize(args)
    else:
        run(args)
