#!/bin/bash
echo "=== qstat ==="
qstat -u jxsl_hcz 2>&1 | head -8
echo "=== out file ==="
tail -30 /public/jxsl_hcz/cogho/cogho_cpu.out 2>/dev/null
echo "=== csv ==="
ls -l /public/jxsl_hcz/cogho_out/cpu/*.csv 2>/dev/null
