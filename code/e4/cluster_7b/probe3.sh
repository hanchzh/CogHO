#!/bin/bash
echo "=== which node has GPUs ==="
pbsnodes -a 2>/dev/null | awk '/^[a-zA-Z0-9]/ {node=$1} /resources_available.ngpus/ {print node, $0}'

echo "=== node properties / queue of that node ==="
n=$(pbsnodes -a 2>/dev/null | awk '/^[a-zA-Z0-9]/ {node=$1} /resources_available.ngpus/ {print node}' | head -1)
echo "node = $n"
[ -n "$n" ] && pbsnodes -a 2>/dev/null | awk -v n="$n" '$1==n {f=1} f {print} f && /^\s*$/ {exit}' | head -40

echo "=== existing conda envs ==="
ls -d /public/jxsl_hcz/envs/* 2>/dev/null
cat /public/jxsl_hcz/.condarc 2>/dev/null

echo "=== conda_create.log tail ==="
tail -5 /public/jxsl_hcz/conda_create.log 2>/dev/null

echo "=== python in that env ==="
for p in /public/jxsl_hcz/envs/*/bin/python; do
  [ -x "$p" ] || continue
  echo "--- $p"
  "$p" -V
  "$p" -c "import torch,transformers;print('torch',torch.__version__,'tf',transformers.__version__,'cuda',torch.cuda.is_available())" 2>&1 | head -3
done

echo "=== gpu queue candidates ==="
qstat -Q 2>/dev/null | awk '{print $1}' | grep -iE "gpu|fat|six|cu" | head -20
echo "=== all queue names ==="
qstat -Q 2>/dev/null | tail -n +3 | awk '{print $1}' | tr '\n' ' '
