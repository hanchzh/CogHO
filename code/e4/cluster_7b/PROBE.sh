#!/bin/bash
# 先在**登录节点**上跑这个，看这台集群到底有什么。
#   bash PROBE.sh
# 把完整输出发回来，再决定走 GPU 还是 CPU 分支。

echo "=== 1. host ==="
hostname; date

echo "=== 2. queues (qstat -Q) ==="
qstat -Q 2>&1 | head -30

echo "=== 3. any GPU in the node list? ==="
pbsnodes -a 2>/dev/null | grep -i -E "gpu|tesla|a100|v100|h100|h800" | head -20
echo "(empty above = no GPU nodes visible to you)"

echo "=== 4. nvidia-smi on the login node ==="
nvidia-smi 2>&1 | head -15

echo "=== 5. modules ==="
module av 2>&1 | head -40

echo "=== 6. python ==="
which python python3 2>&1
python3 -V 2>&1
python -V 2>&1

echo "=== 7. internet from the login node ==="
for u in https://hf-mirror.com https://modelscope.cn https://pypi.tuna.tsinghua.edu.cn https://download.pytorch.org/whl/cpu/; do
  code=$(curl -s -m 8 -o /dev/null -w "%{http_code}" "$u" 2>/dev/null)
  echo "  $code  $u"
done

echo "=== 8. home quota / space ==="
quota -s 2>/dev/null || df -h ~ 2>/dev/null | tail -2
echo "=== done ==="
