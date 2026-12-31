#!/bin/bash
# stop the slow hf download
pkill -f "huggingface-cli" 2>/dev/null
pkill -f "setup2.sh" 2>/dev/null
sleep 1
echo "killed old download"

echo "=== test modelscope speed (first 200 MB of 1.5B safetensors) ==="
url="https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/model.safetensors"
start=$(date +%s)
curl -sL --max-time 60 -r 0-209715199 -o /tmp/ms_test.bin "$url"
rc=$?
end=$(date +%s)
sz=$(stat -c%s /tmp/ms_test.bin 2>/dev/null || echo 0)
echo "curl rc=$rc  got $((sz/1024/1024)) MB in $((end-start)) s  = $((sz/1024/(end-start+1))) KB/s"
rm -f /tmp/ms_test.bin

echo "=== test direct hf-mirror speed ==="
url2="https://hf-mirror.com/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/model.safetensors"
start=$(date +%s)
curl -sL --max-time 30 -r 0-104857599 -o /tmp/hf_test.bin "$url2"
end=$(date +%s)
sz=$(stat -c%s /tmp/hf_test.bin 2>/dev/null || echo 0)
echo "hf-mirror got $((sz/1024/1024)) MB in $((end-start)) s = $((sz/1024/(end-start+1))) KB/s"
rm -f /tmp/hf_test.bin
