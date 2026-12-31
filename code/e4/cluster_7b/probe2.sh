#!/bin/bash
echo "=== ngpus summary over all nodes ==="
pbsnodes -a 2>/dev/null | grep -i "ngpus" | sort | uniq -c

echo "=== modules: python / conda / cuda / torch ==="
module av 2>&1 | grep -iE "python|anaconda|conda|cuda|torch|pytorch|intel" | head -40

echo "=== internet from login node ==="
for u in https://hf-mirror.com https://modelscope.cn https://pypi.tuna.tsinghua.edu.cn https://download.pytorch.org/whl/cpu/; do
  code=$(curl -s -m 8 -o /dev/null -w "%{http_code}" "$u" 2>/dev/null)
  echo "  $code  $u"
done

echo "=== disk ==="
df -h /public/jxsl_hcz | tail -2

echo "=== home ==="
ls -la /public/jxsl_hcz | head -15

echo "=== maybe a conda already? ==="
ls -d /public/jxsl_hcz/*conda* /public/jxsl_hcz/*/*conda* 2>/dev/null | head
which conda 2>/dev/null

echo "=== python3.8+ anywhere ==="
ls /usr/bin/python3* 2>/dev/null
module av 2>&1 | grep -iE "python/3" | head
