#!/bin/bash
P=/public/jxsl_hcz/envs/llmpot/bin/python
echo "--- python ---"
$P -c "import torch,transformers,numpy;print('torch',torch.__version__,'tf',transformers.__version__,'np',numpy.__version__)"
echo "--- models ---"
du -sh /public/jxsl_hcz/models/* 2>/dev/null
ls -l /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/ 2>/dev/null | grep safetensors
echo "--- dl log ---"
tail -3 /public/jxsl_hcz/cogho/dl.log
