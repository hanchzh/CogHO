#!/bin/bash
echo "=== wait for cpu test ==="
for i in $(seq 1 20); do
  s=$(qstat -u jxsl_hcz 2>/dev/null | grep -c 1380002)
  [ "$s" = "0" ] && break
  sleep 5
done
echo "--- cpu_t.out ---"
cat /public/jxsl_hcz/cogho/tmp/cpu_t.out 2>/dev/null | head -20

echo "=== try gpu01 via different queues ==="
for q in cu short six four; do
  echo "--- queue $q"
  qsub -q $q -l nodes=gpu01:ncpus=4 -l walltime=00:02:00 /public/jxsl_hcz/cogho/tmp/t.pbs 2>&1 | head -2
done
echo "=== jobs ==="
qstat -u jxsl_hcz 2>&1 | head -10
