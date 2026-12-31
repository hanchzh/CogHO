#!/bin/bash
echo "=== /public/gpu ==="
ls -la /public/gpu 2>/dev/null | head -30
echo "=== any readme / txt explaining GPU queues ==="
find /public/gpu -maxdepth 2 -iname "*.md" -o -iname "*.txt" -o -iname "README*" 2>/dev/null | head -20
for f in $(find /public/gpu -maxdepth 1 -iname "*.txt" -o -iname "*.md" -o -iname "README*" 2>/dev/null | head -3); do
  echo "--- $f"; head -40 "$f"
done
echo "=== gpu01 node notes ==="
pbsnodes -v gpu01 2>/dev/null | grep -iE "state|properties|comment|ngpus|note" | head -20
echo "=== what queue do jobs on gpu01 come from (if any) ==="
qstat -a 2>/dev/null | head -20
