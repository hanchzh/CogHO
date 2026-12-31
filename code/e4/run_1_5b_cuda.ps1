# Wait for the CUDA wheel, install it, verify, then run the 1.5B GPU measurement.
$ErrorActionPreference = 'Continue'
$wheel = 'D:\wheels\torch-2.11.0+cu128-cp312-cp312-win_amd64.whl'
$target = 2753189216
$py = 'C:\Users\孙鹤瑜\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
$root = 'D:\新建文件夹'
$log = "$root\_cuda_run.log"
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\新建文件夹\cogho_figs\_libs'

function Log($m) { $m | Out-File $log -Append -Encoding utf8 }

"=== runner start $(Get-Date -Format 'HH:mm:ss') ===" | Out-File $log -Encoding utf8

# 1. wait for the download
$deadline = (Get-Date).AddHours(4)
while ((Get-Date) -lt $deadline) {
    if (Test-Path $wheel) {
        $s = (Get-Item $wheel).Length
        if ($s -ge $target) { Log ("wheel complete: {0:N0} bytes" -f $s); break }
    }
    Start-Sleep -Seconds 30
}
if (-not (Test-Path $wheel) -or (Get-Item $wheel).Length -lt $target) {
    Log "download did not finish in time"; exit 1
}

# 2. install (deps already present; --no-index so it does not hit the network)
Log "installing..."
& $py -m pip install --no-input --no-index $wheel *>> $log
Log ("pip exit=" + $LASTEXITCODE)

# 3. verify CUDA
& $py -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" *>> $log

if ($LASTEXITCODE -ne 0) { Log "torch import failed"; exit 1 }

# 4. diagnose first
Log "--- diagnose 1.5B ---"
& $py "$root\e4\diagnose_kv.py" 'D:\models\Qwen2.5-1.5B-Instruct' 256 *>> $log

# 5. measure 1.5B on GPU
Log "--- kv_handover 1.5B cuda ---"
& $py "$root\e4\kv_handover.py" --model 'D:\models\Qwen2.5-1.5B-Instruct' `
    --device cuda --lengths 256,512,1024,2048 --repeats 3 `
    --out "$root\e4\out\cuda" *>> $log
Log ("handover exit=" + $LASTEXITCODE)

# 6. optional third point: 0.5B on GPU (cheap, adds a third size on the GPU axis)
if (Test-Path 'D:\models\Qwen2.5-0.5B-Instruct\model.safetensors') {
    Log "--- kv_handover 0.5B cuda ---"
    & $py "$root\e4\kv_handover.py" --model 'D:\models\Qwen2.5-0.5B-Instruct' `
        --device cuda --lengths 256,512,1024,2048 --repeats 3 `
        --out "$root\e4\out\cuda" *>> $log
    Log ("0.5B exit=" + $LASTEXITCODE)
}

Log "=== done $(Get-Date -Format 'HH:mm:ss') ==="
