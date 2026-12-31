# E5 — minimal small–large LLM agent loop

This directory adds the direct LLM-agent case study requested in the
special-issue review.  It reuses the same Puget Sound AIS day as the
rule-based calibration, but replaces the four reference rules with a real
Qwen2.5 agent loop.

## Models and environment

- Local small model: `Qwen2.5-0.5B-Instruct` or `Qwen2.5-1.5B-Instruct`
- Remote large model: `Qwen2.5-7B-Instruct`
- Cluster env: `/public/jxsl_hcz/envs/llmpot/bin/python`
  (Python 3.11.13, torch 2.2.0+cpu, transformers 4.44.2)
- Hardware: one `fives`/`fivel` 128-core CPU node, 256 GB RAM

## Data

1. `AIS_2023_06_15.zip` (NOAA MarineCadastre daily file, 313 MB) is
   downloaded to the working directory.
2. `filter_ais_stream.py` cuts Puget Sound (47.0–48.5 N, 123.5–122.0 W),
   12:00–18:00, 30 s grid, vessels with at least 8 fixes:

```bash
python filter_ais_stream.py \
  --zip AIS_2023_06_15.zip --out ais_puget_30s.csv \
  --t0 2023-06-15T12:00:00 --t1 2023-06-15T18:00:00 \
  --lat 47.0 48.5 --lon -123.5 -122.0 --min-fix 8
```

3. `agent_tasks.py` builds the deterministic AIS-derived tasks:

```bash
# copy mode: tool result contains the requested fields
python agent_tasks.py --ais ais_puget_30s.csv --scenes 10 \
  --out agent_episodes.json --seed 0 --mode copy

# reason mode: tool result keeps raw facts only
python agent_tasks.py --ais ais_puget_30s.csv --scenes 10 \
  --out agent_episodes_reason.json --seed 0 --mode reason
```

## Agent loop

`agent_loop.py` runs the following sequence per episode:

1. the local small model selects one of four tools
   (`collision_tool`, `route_tool`, `assistance_tool`, `search_tool`);
2. the deterministic tool returns a state object;
3. a handover event occurs (state-level emulation):
   - `full`: the answering model sees the tool state;
   - `none`: the answering model sees no state;
4. the answering model is either the local small model or the 7B remote model.

The large-model conditions therefore use a real small-local tool user + a
large-remote answerer.  The correct tool result is supplied to the answer
step (an oracle for tool selection) so that the state effect is isolated;
tool-choice accuracy is reported separately.

## Run

```bash
# 1.5B local, copy mode, 40 episodes x 4 conditions
qsub run_agent.pbs

# 0.5B local, copy mode
qsub run_agent_05b.pbs

# 1.5B local, reason mode
qsub run_agent_reason.pbs
```

Outputs:

- `out_agent/agent_rows.jsonl`
- `out_agent_05b/agent_rows.jsonl`
- `out_agent_reason/agent_rows.jsonl`

Each row records condition, tool choice, answer JSON, correctness, prompt
tokens, generated tokens, latency, prefill time, KV bytes, and state bytes.

## Analysis

```bash
python analyze_agent.py \
  --rows out_agent/agent_rows.jsonl --outdir analysis_15b
python analyze_agent.py \
  --rows out_agent_05b/agent_rows.jsonl --outdir analysis_05b
python analyze_agent.py \
  --rows out_agent_reason/agent_rows.jsonl --outdir analysis_reason
python combine_agent.py \
  --run copy_1.5B=out_agent/agent_rows.jsonl \
  --run copy_0.5B=out_agent_05b/agent_rows.jsonl \
  --run reason_1.5B=out_agent_reason/agent_rows.jsonl \
  --outdir analysis_combined
```

The analysis writes per-condition success, per-task success, the 2×2 table,
state-unit sizes, KV-cache \(R^\star\), and handover feasibility at several
link rates.

## What this establishes / does not

It is a controlled case study, not an IoT deployment.  The models run on a
CPU node, the handover is emulated at the state level, the tool calls and
tasks are deterministic, and the 7B "remote" model is a separate model role
rather than a separate network host.  The experiment is designed to isolate
whether the state units behave as the R/T/D taxonomy predicts, and whether
state availability or model size carries the task.

## Measured results (40 episodes per condition)

| local tool model | answer model | mode | full state | no state | tool acc |
|---|---|---|---:|---:|---:|
| Qwen2.5-0.5B | Qwen2.5-0.5B | copy | 0.825 | 0.100 | 0.500 |
| Qwen2.5-0.5B | Qwen2.5-7B | copy | 1.000 | 0.100 | 0.500 |
| Qwen2.5-1.5B | Qwen2.5-1.5B | copy | 1.000 | 0.100 | 1.000 |
| Qwen2.5-1.5B | Qwen2.5-7B | copy | 1.000 | 0.100 | 1.000 |
| Qwen2.5-1.5B | Qwen2.5-1.5B | reason | 0.375 | 0.100 | 1.000 |
| Qwen2.5-1.5B | Qwen2.5-7B | reason | 0.850 | 0.100 | 1.000 |

State units (1.5B copy): 88 B transfer-only tool result; 12.37 MiB KV cache,
recomputable in 0.83 s (R* = 125.6 Mbps).  At 1 Mbps the text state transfers
in 0.001 s and the catch-up rebuild takes 0.83 s; carrying the KV cache needs
about 35 Mbps to meet the 3 s deadline.  See
`CogHO_paper_and_code/results/e5_agent/` for row-level results and figures.
