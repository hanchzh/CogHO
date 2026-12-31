#!/bin/bash
echo "--- index total ---"
grep -o '"total_size":[0-9]*' /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/model.safetensors.index.json
echo "--- local shard sum ---"
s=0; for f in /public/jxsl_hcz/models/Qwen2.5-7B-Instruct/model-0000*-of-00004.safetensors; do
  n=$(stat -c%s "$f"); echo "$f $n"; s=$((s+n)); done
echo "sum=$s"
echo "--- expected per shard from index ---"
python3 - <<'EOF'
import json
p = "/public/jxsl_hcz/models/Qwen2.5-7B-Instruct/model.safetensors.index.json"
d = json.load(open(p))
print("total_size", d.get("metadata",{}).get("total_size"))
shards = {}
for k,v in d["weight_map"].items():
    shards[v] = shards.get(v, 0) + 1
for k,v in sorted(shards.items()): print(k, v, "tensors")
EOF
echo "--- tail dl log ---"
tail -3 /public/jxsl_hcz/cogho/dl.log
