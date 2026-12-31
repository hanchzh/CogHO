#!/bin/bash
echo "=== gpu01 ngpus now ==="
pbsnodes -a 2>/dev/null | awk '$1=="gpu01"{f=1} f{print} f&&/^\s*$/{exit}' | grep -iE "state|ngpus|ncpus|platform"
echo "=== ---"
hostname uname
echo "=== submit a tiny CPU test job to fives (ppn must match 128) ==="
mkdir -p /public/jxsl_hcz/cogho/tmp
cat > /public/jxsl_hcz/cogho/tmp/cpu_t.pbs <<'EOF'
#!/bin/sh
#PBS -N cputest
#PBS -q fives
#PBS -l nodes=1:ppn=128
#PBS -l walltime=00:05:00
#PBS -j oe
#PBS -o /public/jxsl_hcz/cogho/tmp/cpu_t.out
#PBS -V
cd $PBS_O_WORKDIR
hostname
nproc
python3 -V 2>&1
ls /public/jxsl_hcz/envs/llmpot/bin/python
echo DONE
EOF
qsub /public/jxsl_hcz/cogho/tmp/cpu_t.pbs 2>&1
sleep 5
qstat -u jxsl_hcz 2>&1 | head -8
