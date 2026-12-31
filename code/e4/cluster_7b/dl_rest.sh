#!/bin/bash
# wait for 7B download to complete, then fetch 0.5B and check all
target=15231233024
for i in $(seq 1 40); do
  s=0
  for f in /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/model-0000*-of-00004.safetensors; do
    s=$((s + $(stat -c%s "$f" 2>/dev/null || echo 0)))
  done
  echo "t=${i}: 7B sum=$s / $target"
  [ "$s" -ge "$target" ] && break
  sleep 15
done

echo "=== 0.5B download ==="
M05=https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master
D=/public/jxsl_hcz/models/Qwen2.5-0.5B-Instruct
mkdir -p $D
for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors; do
  [ -s "$D/$f" ] && { echo "skip $f"; continue; }
  echo "get $f"
  curl -sL -C - --retry 3 -o "$D/$f" "$M05/$f"
done
du -sh /public/jxsl_hcz/models/*

echo "=== verify 7B sizes ==="
s=0; for f in /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/model-0000*-of-00004.safetensors; do s=$((s+$(stat -c%s "$f"))); done
echo "7B sum=$s (expected $target)"
echo "=== done $(date) ==="
