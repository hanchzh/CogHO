#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Combine multiple e5 agent runs into one table and figure."""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=path/to/agent_rows.jsonl")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    runs = {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        runs[label] = load(path)
    os.makedirs(args.outdir, exist_ok=True)
    lines = ["# Agent runs summary\n"]
    lines.append("| run | condition | n | success | tool acc | gen s | KV MiB |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for label, rows in runs.items():
        conds = defaultdict(list)
        for r in rows:
            conds[r["condition"]].append(r)
        for c in sorted(conds):
            sub = conds[c]
            kv = [((r["kv_bytes"] or 0) / 2**20) for r in sub if r["kv_bytes"]]
            lines.append(
                f"| {label} | {c} | {len(sub)} | "
                f"{np.mean([r['correct'] for r in sub]):.3f} | "
                f"{np.mean([r['tool_correct'] for r in sub]):.3f} | "
                f"{np.mean([r['gen_s'] for r in sub]):.1f} | "
                f"{(np.mean(kv) if kv else float('nan')):.2f} |")
    with open(os.path.join(args.outdir, "agent_combined.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    labels = list(runs)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(labels))
    width = 0.2
    for j, (model, state) in enumerate(
            [("small", "full"), ("small", "none"), ("large", "full"), ("large", "none")]):
        vals = []
        for label in labels:
            sub = [r for r in runs[label]
                   if r["condition"] == f"{model}_{state}"]
            vals.append(np.mean([r["correct"] for r in sub]) if sub else np.nan)
        nice = {"small_full": "local full", "small_none": "local none",
                "large_full": "remote full", "large_none": "remote none"}
        ax.bar(x + (j - 1.5) * width, vals, width,
               label=nice[f"{model}_{state}"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("success")
    ax.set_title("Agent success across runs")
    ax.legend(fontsize=7, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.outdir, f"fig_agent_runs.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote", args.outdir)


if __name__ == "__main__":
    raise SystemExit(main())
