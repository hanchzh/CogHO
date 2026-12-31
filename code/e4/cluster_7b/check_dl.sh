#!/bin/bash
f=$(find /public/jxsl_hcz/models/Qwen2.5-1.5B-Instruct/.cache -name "*.incomplete" 2>/dev/null | head -1)
if [ -z "$f" ]; then echo "no incomplete file (maybe done)"; else
  a=$(stat -c%s "$f"); sleep 20; b=$(stat -c%s "$f")
  echo "rate $(( (b-a)/20/1024 )) KB/s   now $(( b/1024/1024 )) MB"
fi
ls -l /public/jxsl_hcz/models/Qwen2.5-1.5B-Instruct/model.safetensors 2>/dev/null | awk '{print "safetensors:", $5}'
tail -2 /public/jxsl_hcz/cogho/setup2.log
