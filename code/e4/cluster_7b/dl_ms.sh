#!/bin/bash
set -u
dl() {
  base="$1"; dst="$2"; shift 2
  mkdir -p "$dst"
  for f in "$@"; do
    if [ -s "$dst/$f" ]; then echo "skip $f ($(stat -c%s "$dst/$f") bytes)"; continue; fi
    echo "=== $(date +%H:%M:%S) get $f ==="
    curl -sL -C - --retry 3 --retry-delay 2 -o "$dst/$f" "$base/$f" || echo "FAILED $f"
  done
}

M15=https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master
M7=https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master

dl "$M15" /public/jxsl_hcz/models/Qwen2.5-1.5B-Instruct \
   config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors

dl "$M7" /public/jxsl_hcz/models/Qwen2.5-7B-Instruct \
   config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json \
   model.safetensors.index.json \
   model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
   model-00003-of-00004.safetensors model-00004-of-00004.safetensors

echo "=== $(date +%H:%M:%S) done ==="
du -sh /public/jxsl_hcz/models/*
ls -l /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/
