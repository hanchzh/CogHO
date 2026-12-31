# CogHO: code for state handover in small--large model collaboration

Code accompanying the manuscript **"Can the Local Model Cover It? Feasibility
of State Handover for Small--Large Model Collaboration in AI-Agent-Enabled
IoT"**.

Repository: <https://github.com/hanchzh/CogHO>

This is a **code-only** repository. It contains the experiment and
figure-generation code. Derived CSV/JSON results, reported figures, the
manuscript source, the raw AIS records, the LTE traces and model weights are
not redistributed here.

## Contents

- `code/e0/` -- AIS preprocessing, coverage calibration, selection and
  value-model experiments.
- `code/e1/` -- feasibility, phase-diagram, epsilon, energy and
  multi-agent/allocation computations.
- `code/e2/` -- per-unit transfer/recompute threshold measurement.
- `code/e3/` -- state-handover testbed and LTE trace analysis.
- `code/e4/` -- KV-cache handover and size-scaling measurements.
- `code/e5/` -- the controlled Qwen2.5 small--large LLM-agent pilot.
- `code/figs/` -- the schematic figures (including the agent-state control
  diagram).
- `run_all.ps1` -- Windows/PowerShell driver for the main experiment and
  figure-generation stages. Individual Python scripts can also be run
  directly.

## Requirements

- Python 3.10 or newer.
- See `requirements.txt` for the Python packages.
- `torch` and `transformers` are needed only for the KV-cache and LLM-agent
  measurements.
- A filtered AIS CSV is required by the main calibration. Start from the
  public NOAA MarineCadastre AIS data for Puget Sound and use
  `code/e0/filter_ais.py`; pass the resulting file with
  `run_all.ps1 -Ais <path>`.
- The LTE experiments use the public Ghent University throughput traces. Set
  the input path/pattern in `code/e3/trace_lte.py`.

The raw data are not included in the repository. See the paper for the exact
data sources and the filtering windows.

## Running

From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\run_all.ps1 -Ais .\data\ais_puget_30s.csv
```

Useful options:

```powershell
.\run_all.ps1 -Ais .\data\ais_puget_30s.csv -SkipHeavy
.\run_all.ps1 -Ais .\data\ais_puget_30s.csv -WithLLM `
    -KvModel .\models\Qwen2.5-0.5B-Instruct
```

`run_all.ps1` writes regenerated outputs under `code/e*/out/`. It deliberately
does not build the manuscript. The LLM-agent pilot in `code/e5/` has additional
setup notes in `code/e5/README.md`.

## Notes

- The scripts are research code and preserve the experiment-specific paths
  and PBS scripts used for the 128-core CPU and GPU runs.
- `code/e5/` contains the agent loop, task construction, aggregation and the
  PBS scripts for the 0.5B/1.5B/7B conditions.
- Some plots in the manuscript were assembled from derived tables in the
  authors' working tree; the underlying experiment scripts are included, but
  those intermediate tables are not part of this code-only repository.

## License

The code is released under the MIT License; see `LICENSE`.
