#!/bin/bash
echo "=== qmgr (all queues the server knows) ==="
qmgr -c "print queue" 2>&1 | head -20

echo "=== try list queues via qstat -Qf (all) names ==="
qstat -Q 2>/dev/null | tail -n +3 | awk '{print $1}' | sort | tr '\n' ' '; echo

echo "=== docs / gpu info on the cluster ==="
ls /public 2>/dev/null | head -20
ls /public/app 2>/dev/null | head -20
find /public -maxdepth 3 -iname "*gpu*" 2>/dev/null | head -20
find /public -maxdepth 3 -iname "*cuda*" 2>/dev/null | head -10

echo "=== modules mentioning cuda ==="
module av 2>&1 | grep -i cuda | head

echo "=== any gpu in /usr/local ==="
ls /usr/local 2>/dev/null | head
