#!/bin/bash
echo "=== probe candidate GPU queue names ==="
for q in gpu gpu01 gpupar cuda gpupar_pbs ai fat; do
  out=$(qstat -Qf $q 2>&1 | head -2)
  echo "--- $q: $out"
done

echo "=== nodes by platform (all) ==="
pbsnodes -a 2>/dev/null | awk '/^[a-zA-Z0-9]/{n=$1} /resources_available.platform/{print $NF}' | sort | uniq -c | head

echo "=== try submit: request gpu01 by name ==="
mkdir -p /public/jxsl_hcz/cogho/tmp
cat > /public/jxsl_hcz/cogho/tmp/t.pbs <<'EOF'
#!/bin/sh
#PBS -N gputest
#PBS -q fat
#PBS -l nodes=gpu01:ncpus=4
#PBS -l walltime=00:02:00
#PBS -j oe
#PBS -o /public/jxsl_hcz/cogho/tmp/t.out
#PBS -V
hostname
nvidia-smi 2>&1 | head -12
echo DONE
EOF
qsub /public/jxsl_hcz/cogho/tmp/t.pbs 2>&1
sleep 3
qstat -u jxsl_hcz 2>&1 | head -8
