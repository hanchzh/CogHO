#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise e5 agent rows, write CSVs/markdown, and plot paper figures."""

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def summarize(rows):
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition"]].append(r)
    out = []
    for cond, sub in sorted(by_cond.items()):
        out.append({
            "condition": cond,
            "n": len(sub),
            "success": mean([r["correct"] for r in sub]),
            "primary_success": mean([r["primary_correct"] for r in sub]),
            "mean_prompt_tokens": mean([r["prompt_tokens"] for r in sub]),
            "mean_new_tokens": mean([r["new_tokens"] for r in sub]),
            "mean_gen_s": mean([r["gen_s"] for r in sub]),
            "mean_prefill_s": mean([r["prefill_s"] for r in sub]),
            "mean_kv_mb": mean([(r["kv_bytes"] or 0) / 2**20 for r in sub]),
            "mean_memory_bytes": mean([r["memory_bytes"] for r in sub]),
            "mean_tool_result_bytes": mean([r["tool_result_bytes"] for r in sub]),
            "tool_accuracy": mean([r["tool_correct"] for r in sub]),
        })
    return out


def by_task(rows):
    keys = sorted({(r["task"], r["condition"]) for r in rows})
    out = []
    for task, cond in keys:
        sub = [r for r in rows if r["task"] == task and r["condition"] == cond]
        out.append({"task": task, "condition": cond, "n": len(sub),
                    "success": mean([r["correct"] for r in sub])})
    return out


def state_units(rows):
    # one row per episode for the local full-state condition
    sub = [r for r in rows if r["condition"] == "small_full"]
    if not sub:
        sub = [r for r in rows if r["condition"].endswith("_full")]
    rstar = [((r["kv_bytes"] or 0) * 8 / r["prefill_s"] / 1e6)
             for r in sub if r.get("prefill_s")]
    tool_b = mean([r["tool_result_bytes"] for r in sub])
    kv_b = mean([(r["kv_bytes"] or 0) for r in sub])
    return {
        "n": len(sub),
        "tool_result_bytes": tool_b,
        "memory_bytes": mean([r["memory_bytes"] for r in sub]),
        "kv_mb": kv_b / 2**20,
        "transfer_only_fraction": tool_b / max(1.0, tool_b + kv_b),
        "prompt_tokens": mean([r["prompt_tokens"] for r in sub]),
        "prefill_s": mean([r["prefill_s"] for r in sub]),
        "rstar_mbps": mean(rstar),
    }


def handover(rows):
    """State handover feasibility for the local model at several link rates.

    Full state: transfer the textual state and re-prefill the KV cache (R).
    Carry-KV is shown as the alternative: transfer the KV bytes (R) directly.
    """
    sub = [r for r in rows if r["condition"] == "small_full"]
    out = []
    for rate in (1, 2, 5, 10, 20, 50, 100, 150, 200):
        tx = mean([(r["memory_bytes"] * 8 / rate / 1e6) for r in sub])
        kv_tx = mean([((r["kv_bytes"] or 0) * 8 / rate / 1e6) for r in sub])
        tre = mean([r["prefill_s"] for r in sub if r.get("prefill_s")])
        ready_rebuild = max(tx, tre) + 0.05
        ready_carry = max(tx, kv_tx) + 0.05
        out.append({
            "rate_mbps": rate,
            "text_tx_s": tx,
            "kv_tx_s": kv_tx,
            "prefill_s": tre,
            "ready_rebuild_s": ready_rebuild,
            "ready_carry_s": ready_carry,
            "rebuild_feasible": bool(tx <= 2.0 and ready_rebuild <= 3.0),
            "carry_feasible": bool(tx <= 2.0 and ready_carry <= 3.0),
        })
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows, outdir):
    summaries = summarize(rows)
    labels = [s["condition"] for s in summaries]
    vals = [s["success"] for s in summaries]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(labels, vals, color=["#4a6fa5", "#c1594b", "#7a9cc6", "#d98f86"][:len(labels)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("task success")
    ax.set_title("Small–large agent loop: state availability vs model size")
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_agent_success.{ext}"), dpi=200)
    plt.close(fig)

    # 2x2 heatmap
    conditions = {s["condition"]: s for s in summaries}
    mat = np.zeros((2, 2))
    for i, model in enumerate(("small", "large")):
        for j, state in enumerate(("full", "none")):
            mat[i, j] = conditions.get(f"{model}_{state}", {}).get("success", np.nan)
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["state full", "state none"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["local small", "remote large"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.55 else "black", fontsize=12)
    ax.set_title("Success of the 2×2 agent experiment")
    fig.colorbar(im, ax=ax, fraction=0.046, label="success")
    fig.subplots_adjust(left=0.28, right=0.88, top=0.88, bottom=0.16)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_agent_2x2.{ext}"), dpi=200)
    plt.close(fig)

    # by task
    bt = by_task(rows)
    tasks = sorted({x["task"] for x in bt})
    conds = sorted({x["condition"] for x in bt})
    x = np.arange(len(tasks))
    width = 0.8 / max(1, len(conds))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for k, c in enumerate(conds):
        ys = [next((x["success"] for x in bt if x["task"] == t and x["condition"] == c),
                   np.nan) for t in tasks]
        ax.bar(x + (k - (len(conds) - 1) / 2) * width, ys, width, label=c)
    ax.set_xticks(x); ax.set_xticklabels(tasks)
    ax.set_ylim(0, 1.05); ax.set_ylabel("success")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_agent_by_task.{ext}"), dpi=200)
    plt.close(fig)

    # state sizes
    su = state_units(rows)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    names = ["tool result\n(T)", "text state\n(T+R)", "KV cache\n(R)"]
    vals = [max(su["tool_result_bytes"], 1), max(su["memory_bytes"], 1),
            max(su["kv_mb"] * 2**20, 1)]
    ax.bar(names, vals, color=["#c1594b", "#7a7a7a", "#4a6fa5"])
    ax.set_yscale("log")
    ax.set_ylabel("bytes (log)")
    ax.set_title("Measured state units in the agent")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.2, f"{v:,.0f} B", ha="center", fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_agent_state_sizes.{ext}"), dpi=200)
    plt.close(fig)

    # handover
    ho = handover(rows)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    rates = [h["rate_mbps"] for h in ho]
    ax.plot(rates, [h["ready_rebuild_s"] for h in ho], "o-", label="rebuild KV")
    ax.plot(rates, [h["ready_carry_s"] for h in ho], "s--", label="carry KV")
    ax.axhline(3.0, color="k", ls=":", lw=0.8, label="T_dl")
    ax.set_xlabel("link rate (Mbps)")
    ax.set_ylabel("state ready time (s)")
    ax.set_title("Agent handover: carry vs re-prefill")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"fig_agent_handover.{ext}"), dpi=200)
    plt.close(fig)


def markdown_report(rows, outdir):
    S = summarize(rows)
    T = by_task(rows)
    U = state_units(rows)
    H = handover(rows)
    lines = []
    lines.append("# Small–large LLM agent loop: measured results\n")
    lines.append(f"Episodes: {len(rows)//max(1,len(S))} x {len(S)} conditions = {len(rows)} rows\n")
    lines.append("## Overall success\n")
    lines.append("| condition | n | success | primary | prompt tok | gen s | KV MiB | tool acc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in S:
        lines.append(f"| {s['condition']} | {s['n']} | {s['success']:.3f} | "
                     f"{s['primary_success']:.3f} | {s['mean_prompt_tokens']:.0f} | "
                     f"{s['mean_gen_s']:.1f} | {s['mean_kv_mb']:.2f} | "
                     f"{s['tool_accuracy']:.3f} |")
    lines.append("\n## 2x2 success\n")
    lines.append("| model | state full | state none |")
    lines.append("|---|---:|---:|")
    by = {s["condition"]: s["success"] for s in S}
    for m in ("small", "large"):
        lines.append(f"| {m} | {by.get(m+'_full', float('nan')):.3f} | "
                     f"{by.get(m+'_none', float('nan')):.3f} |")
    lines.append("\n## State units (small full)\n")
    lines.append(f"- tool result: {U['tool_result_bytes']:.0f} B (transfer-only)")
    lines.append(f"- text state: {U['memory_bytes']:.0f} B")
    lines.append(f"- KV cache: {U['kv_mb']:.2f} MiB (recomputable via re-prefill)")
    lines.append(f"- transfer-only fraction of bytes: {U['transfer_only_fraction']:.2e}")
    if "small_full" in by and "small_none" in by:
        lines.append(f"- state contribution (small full - small none): "
                     f"{by['small_full'] - by['small_none']:.3f}")
    if "large_full" in by and "large_none" in by:
        lines.append(f"- state contribution (large full - large none): "
                     f"{by['large_full'] - by['large_none']:.3f}")
    lines.append(f"- prefill: {U['prefill_s']:.2f} s; R* = {U['rstar_mbps']:.1f} Mbps")
    lines.append("\n## Handover feasibility\n")
    lines.append("| R (Mbps) | text tx (s) | KV tx (s) | prefill (s) | ready rebuild (s) | rebuild feasible | carry feasible |")
    lines.append("|---:|---:|---:|---:|---:|---|---|")
    for h in H:
        lines.append(f"| {h['rate_mbps']} | {h['text_tx_s']:.4f} | {h['kv_tx_s']:.3f} | "
                     f"{h['prefill_s']:.2f} | {h['ready_rebuild_s']:.2f} | "
                     f"{h['rebuild_feasible']} | {h['carry_feasible']} |")
    lines.append("\n## By task\n")
    lines.append("| task | condition | n | success |")
    lines.append("|---|---|---:|---:|")
    for t in T:
        lines.append(f"| {t['task']} | {t['condition']} | {t['n']} | {t['success']:.3f} |")
    with open(os.path.join(outdir, "agent_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    rows = load_rows(args.rows)
    os.makedirs(args.outdir, exist_ok=True)
    write_csv(os.path.join(args.outdir, "agent_summary.csv"), summarize(rows))
    write_csv(os.path.join(args.outdir, "agent_by_task.csv"), by_task(rows))
    write_csv(os.path.join(args.outdir, "agent_state_units.csv"), [state_units(rows)])
    write_csv(os.path.join(args.outdir, "agent_handover.csv"), handover(rows))
    markdown_report(rows, args.outdir)
    plot(rows, args.outdir)
    print(f"wrote analysis to {args.outdir} ({len(rows)} rows)")


if __name__ == "__main__":
    raise SystemExit(main())
