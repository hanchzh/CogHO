#!/bin/bash
echo "=== poll gpu test jobs ==="
for i in $(seq 1 12); do
  out=$(qstat -u jxsl_hcz 2>/dev/null | grep -E "1380003|1380004|1380006")
  echo "--- t=${i}0s"; echo "$out"
  [ -z "$out" ] && break
  sleep 10
done
echo "=== t.out ==="
cat /public/jxsl_hcz/cogho/tmp/t.out 2>/dev/null | head -30
echo "=== also check qstat -f for one job (why queued?) ==="
qstat -f 1380003 2>/dev/null | grep -iE "Job State|comment|queue|error" | head -10
