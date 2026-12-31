#!/bin/bash
echo "=== modelscope file list (7B) ==="
curl -s "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-7B-Instruct/repo/files?Revision=master&Root=" \
  | tr ',' '\n' | grep -oE '"Name":"[^"]+"|"Type":"[^"]+"' | head -40
echo
echo "=== 1.5B ==="
curl -s "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-1.5B-Instruct/repo/files?Revision=master&Root=" \
  | tr ',' '\n' | grep -oE '"Name":"[^"]+"|"Type":"[^"]+"' | head -40
