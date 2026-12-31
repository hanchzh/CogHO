#!/bin/bash
# Install the deps and download both models, in the background on the login node.
set -u
P=/public/jxsl_hcz/envs/llmpot/bin/python
LOG=/public/jxsl_hcz/cogho/setup2.log
exec > "$LOG" 2>&1

echo "=== $(date) install ==="
$P -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    transformers==4.44.2 safetensors numpy==1.26.4 tokenizers==0.19.1 huggingface_hub==0.24.6
echo "pip exit=$?"

$P -c "import torch,transformers,numpy;print('torch',torch.__version__,'tf',transformers.__version__,'numpy',numpy.__version__)"

echo "=== $(date) download 1.5B ==="
export HF_ENDPOINT=https://hf-mirror.com
HUB=/public/jxsl_hcz/envs/llmpot/bin/huggingface-cli
mkdir -p /public/jxsl_hcz/models/Qwen2.5-1.5B-Instruct
$HUB download Qwen/Qwen2.5-1.5B-Instruct --local-dir /public/jxsl_hcz/models/Qwen2.5-1.5B-Instruct
echo "1.5B exit=$?"

echo "=== $(date) download 7B ==="
mkdir -p /public/jxsl_hcz/models/Qwen2.5-7B-Instruct
$HUB download Qwen/Qwen2.5-7B-Instruct --local-dir /public/jxsl_hcz/models/Qwen2.5-7B-Instruct
echo "7B exit=$?"

echo "=== $(date) sizes ==="
du -sh /public/jxsl_hcz/models/*
echo "=== done ==="
