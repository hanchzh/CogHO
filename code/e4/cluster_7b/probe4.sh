#!/bin/bash
echo "=== gpu01 properties ==="
pbsnodes -a 2>/dev/null | awk '$1=="gpu01" {f=1} f {print} f && /^\s*$/ {exit}' | grep -iE "properties|ngpus|gpu_id|platform|mem|ncpus" | head -20

echo "=== queue details (look for gpu / node assignment) ==="
for q in cu fat six seven fivel fives four short; do
  echo "--- $q"
  qstat -Qf $q 2>/dev/null | grep -iE "queue_type|resources_default|node|partition|priority" | head -8
done

echo "=== llmpot env packages ==="
/public/jxsl_hcz/envs/llmpot/bin/pip list 2>/dev/null | grep -iE "torch|transform|numpy|safetensor|tokenizer|accelerate" 

echo "=== python in llmpot ==="
/public/jxsl_hcz/envs/llmpot/bin/python -V 2>&1
/public/jxsl_hcz/envs/llmpot/bin/python -c "import torch;print(torch.__version__)" 2>&1 | tail -1
