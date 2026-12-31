#!/bin/bash
echo "=== user + groups ==="
id
groups

echo "=== nodes whose platform is gjcxyjy_par / gpu-like ==="
pbsnodes -a 2>/dev/null | awk '/^[a-zA-Z0-9]/{n=$1} /resources_available.platform/{print n, $NF}' | grep -iE "gjc|gpu|fat"

echo "=== gjcxyjy_par queue full ==="
qstat -Qf gjcxyjy_par 2>/dev/null | head -40

echo "=== does gpu01 belong to any queue? check 'properties' ==="
pbsnodes -a 2>/dev/null | awk '$1=="gpu01"{f=1} f{print} f&&/^\s*$/{exit}' | grep -iE "properties|vnode|state" | head

echo "=== jobs currently on gpu01 ==="
pbsnodes -a 2>/dev/null | awk '$1=="gpu01"{f=1} f{print} f&&/^\s*$/{exit}' | grep -iE "jobs|assigned.ngpus"
