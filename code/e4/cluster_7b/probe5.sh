#!/bin/bash
echo "=== platform of every queue ==="
qstat -Qf 2>/dev/null | awk '/^Queue:/{q=$2} /resources_default.platform/{print q, $NF}' | sort -u

echo "=== raw grep gpupar ==="
qstat -Qf 2>/dev/null | grep -B8 -i "gpupar" | head -40

echo "=== all queue names again ==="
qstat -Q 2>/dev/null | tail -n +3 | awk '{print $1}' | tr '\n' ' '; echo

echo "=== pbsnodes: which nodes belong to gpupar ==="
pbsnodes -a 2>/dev/null | awk '/^[a-zA-Z0-9]/{n=$1} /resources_available.platform/{print n, $NF}' | grep -i gpu
