#!/bin/bash
echo "=== clean up the never-runnable gpu tests ==="
for j in 1380003 1380004 1380006; do qdel $j 2>&1; done
sleep 2
qstat -u jxsl_hcz 2>&1 | head -5

echo "=== llmpot env: what exists ==="
P=/public/jxsl_hcz/envs/llmpot/bin/python
$P -V
$P -m pip --version
$P -m pip list 2>/dev/null | head -20

echo "=== can we install from Tsinghua? ==="
$P -m pip download --no-deps -d /tmp/_t transformers==4.44.2 2>&1 | tail -3
ls -la /tmp/_t 2>/dev/null | head
