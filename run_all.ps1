# run_all.ps1 -- reproduce every figure and every number in the paper.
#
#   .\run_all.ps1                 # full run (~15 min; e2 does real transfers)
#   .\run_all.ps1 -SkipHeavy      # skip the slow stages (~5 min)
#   .\run_all.ps1 -WithLLM        # also re-run the Qwen2.5 KV measurement
#
# Requires: Python 3 with the packages in requirements.txt, and the filtered
# AIS csv (see code\e0\filter_ais.py).  Raw AIS/LTE data are not redistributed.
#
# E10 (KV handover) needs torch + transformers and a local copy of
# Qwen2.5-0.5B-Instruct.  It is skipped when the model is absent; the figure
# step still runs, because it reads the committed CSV.

param(
    [string]$Ais = (Join-Path $PSScriptRoot 'data\ais_puget_30s.csv'),
    [string]$Python = 'python',
    [string]$KvModel = (Join-Path $PSScriptRoot 'models\Qwen2.5-0.5B-Instruct'),
    [switch]$SkipHeavy,
    [switch]$WithLLM
)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'code'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $PSScriptRoot

function Step($name, $script, $extra) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $callArgs = @((Join-Path $root $script)) + $extra
    & $Python @callArgs
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
    $sw.Stop()
    Write-Host ("    ok, {0:N0}s" -f $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
}

if (-not (Test-Path $Ais)) { throw "AIS csv not found: $Ais" }
if (-not (Test-Path $Python)) { throw "python not found: $Python" }

# ---- E0: calibration and the ranking gate -------------------------------
Step 'E0 calibration'      'e0\e0_calib.py'          @('--ais', $Ais, '--scenes', '400')
Step 'G1 ranking gate'     'e0\rank_test.py'         @()
if (-not $SkipHeavy) {
    Step 'G2 saturation'   'e0\fig_quality_curve.py' @('--ais', $Ais)
}
Step 'G3 clutter sweep'    'e0\clutter_sweep.py'     @()
if (-not $SkipHeavy) {
    Step 'G4 implementation' 'e0\impl_compare.py'    @('--ais', $Ais)
}
Step 'G5 traffic audit'    'e0\traffic_map_audit.py' @('--ais', $Ais)
Step 'Fig. 1 motivation'   'e0\fig1_counterexample.py' @()
Step 'E6 learned rule'     'e0\e6_learned_q1.py'    @('--ais', $Ais)

# ---- E1 / E3: feasibility (computed from the calibrated matrix) ---------
Step 'E1 phase diagram'    'e1\e1_phase.py'          @()
Step 'E1b tau sweep'       'e1\e1b_tau_sweep.py'     @()
Step 'E3 epsilon sweep'    'e1\e3_epsilon.py'        @()
Step 'E4 multi-agent'       'e1\e4_multiagent.py'     @()
Step 'E7 energy'            'e1\e7_energy.py'          @()
Step 'E8 testbed'           'e3\testbed_handover.py'  @()
Step 'E9 LTE traces'        'e3\trace_lte.py'         @()
if ($WithLLM -or (Test-Path $KvModel)) {
    Step 'E10 KV handover'  'e4\kv_handover.py'       @('--model', $KvModel, '--lengths', '256,512,1024,2048', '--repeats', '2')
} else {
    Write-Host "`n[skip] E10 measurement: model not found at $KvModel" -ForegroundColor Yellow
    Write-Host "       set -KvModel or -WithLLM to re-measure; the figure below still runs." -ForegroundColor Yellow
}
Step 'E10 figure'          'e4\fig_kv.py'            @()

# ---- optional: the GPU regime (needs a CUDA build of torch) -------------
$gpuModel = Join-Path $PSScriptRoot 'models\Qwen2.5-1.5B-Instruct'
$hasCuda = $false
if (Test-Path $gpuModel) {
    try { $hasCuda = (& $Python -c "import torch;print(torch.cuda.is_available())" 2>$null) -match 'True' } catch { $hasCuda = $false }
}
if ($WithLLM -and $hasCuda) {
    Step 'E10 KV handover GPU' 'e4\kv_handover.py' @('--model', $gpuModel, '--device', 'cuda', '--lengths', '256,512,1024,2048', '--repeats', '3', '--out', (Join-Path $root 'e4\out\cuda'))
} else {
    Write-Host "`n[skip] E10 GPU: no CUDA build or model missing" -ForegroundColor Yellow
}
Step 'E11 absolute metric'  'e1\e11_absolute.py'     @('--ais', $Ais, '--scenes', '400')
Step 'E12 LOO for a'        'e2\e2_loo.py'           @()
Step 'E13 pairwise'         'e0\e13_pairwise.py'     @('--ais', $Ais, '--scenes', '300')
Step 'E14 weight sweep'     'e1\e14_weights.py'      @('--draws', '500')
Step 'E14 figure'           'e1\fig_weights.py'      @()

# ---- E2: real transfer + real recompute (the slow one) ------------------
if (-not $SkipHeavy) {
    Step 'E2 R* verification' 'e2\e2_rstar.py'       @()
}

# ---- cross-day stability (needs the other two days) ---------------------
$days = @($Ais)
foreach ($suffix in @('0616', '0617')) {
    $p = Join-Path (Split-Path -Parent $Ais) "ais_puget_$suffix.csv"
    if (Test-Path $p) { $days += $p }
}
if ($days.Count -ge 2) {
    Step 'E5 cross-day' 'e0\cross_day.py' @('--files', ($days -join ','))
} else {
    Write-Host "`n[skip] cross-day: only one day of AIS available" -ForegroundColor Yellow
}

# ---- schematics and the PDF --------------------------------------------
Step 'Fig. 2/3/4/7 schematics' 'figs\schematics.py' @()

Write-Host "`nAll stages completed." -ForegroundColor Green
