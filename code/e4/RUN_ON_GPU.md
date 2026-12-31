# 在外部 GPU 机器上跑 KV-cache 实验

**目的**：在真实 GPU 上补三个点，同时回答审稿意见的 M1（要有真正的 LLM 实验）和"no edge GPU is used"。

**预计耗时**：装环境 10 分钟 + 每个模型 2–10 分钟。全跑完约 40 分钟。

---

## 1. 环境

```bash
python -m venv kv && source kv/bin/activate      # Windows: kv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.44.2 safetensors==0.4.5
```

> 版本钉死是有原因的：transformers 5.x 的 API 和 hub 2.x 的依赖链会引入我们没测过的行为。4.44.2 是本文用的版本。

检查：

```bash
python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
```

必须看到 `True`。

---

## 2. 模型

四个，同一族、同一精度（fp16）、不要量化：

| 模型 | 大小 | 显存（fp16） | 建议卡 |
|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 1 GB | ~2 GB | 任意 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 3 GB | ~5 GB | 8 GB |
| `Qwen/Qwen2.5-3B-Instruct` | 6 GB | ~9 GB | 16 GB |
| `Qwen/Qwen2.5-7B-Instruct` | 15 GB | ~20 GB | **24 GB** |

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ./qwen7b
```

国内可设 `export HF_ENDPOINT=https://hf-mirror.com`；或用 ModelScope。

> **不要用 4-bit / 8-bit 量化。** 量化会改变 prefill 的 kernel 和吞吐，得到的新点和已有的两个点不可比，反而给审稿人一个新问题。

---

## 3. 跑

把 `kv_handover.py` 拷到机器上，然后每个模型跑一次：

```bash
python kv_handover.py --model ./qwen7b --device cuda \
    --lengths 256,512,1024,2048,4096 --repeats 2 --out out
```

- `--lengths` 按显存调整；7B 在 24 GB 上跑到 4096 比较稳，8192 可能 OOM
- `--repeats 2` 取中位数；`1` 也行，只是抖一点
- 4k 以上不是必须，能在 4096 上给出一个点就够

**产出**：每个模型一个 `out/kv_<model>.csv`，六列：
`tokens, kv_bytes, kv_bytes_analytic, t_re_s, R_star_mbps, R_star_serial_mbps, token_overhead_pct`

**跑之前请确认**：`kv_bytes` 和 `kv_bytes_analytic` 两列必须相等。如果不等，说明缓存对象的 API 变了，先别管结果，把错误发我。

---

## 4. 把什么发回来

只要 `out/` 下的 4 个 CSV。**不需要模型、不需要日志。**

另外请记下三行，论文里要写：

```
GPU 型号:        （nvidia-smi --query-gpu=name --format=csv,noheader）
torch 版本:
transformers 版本:
```

---

## 5. 这批数据会改变什么

**先说结论：在 GPU 上 $R^\star$ 会跳到 Gbps 量级。**

$\tau^{re}$ 是 prefill 的墙钟时间，GPU 比 CPU 快 20–50 倍，而 KV 字节数不变，所以

$$R^\star = \frac{s_\kappa}{t^{re}}$$

会按同样的倍数上升——**从 60–80 Mbps 变成 1.5–4 Gbps**。

这不是把结论推翻，而是**把结论说得更准**：

- 崩塌（本地方案不存在）仍然成立——它只依赖"能不能重建"
- 但"唯一杠杆是链路"要改成：**当输入比重建状态便宜得多时，正确的做法是传输入而不是传状态**

后者恰恰是"小-大模型协同"真正关心的：传 prompt token 几乎不要钱，传 KV cache 很贵。**这个结论比现在的版本更有用。**

而且 7B 那个点正好补上审稿人点名要的规模。

---

## 6. 如果只能跑一个

跑 **7B**。理由是审稿人点名要它，而 GPU 上不需要量化就能跑，正好把"7B 必须 4-bit"这个混杂排除掉。

如果还能跑第二个，跑 **3B**——它和 7B 一起，把"$R^\star$ 对规模不敏感"从两点变成四点。
