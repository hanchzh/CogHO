# GPU 上补 KV-cache 实验：实验方案

**文档状态**：预注册（在跑之前固定设计、预测与判定规则）
**日期**：2026-12-22
**目的**：把论文 §VI-K 里那句 "we have not run it" 变成测量，同时回答审稿意见的 M1（"no language model is run"）与 "no edge GPU is used"。

**2026-12-23 更新**：0.5B 与 1.5B 已在笔记本 GPU 上实测并接入论文（数值见 `results/kv_gpu/`）。
**7B 的执行方案见 `PLAN_7B.md`**——那里按实测数据复核了预测与判定区间（本文件的 §3 是跑前预测，保留不改）。

---

## 0. 一句话

在**同一块 GPU**、**同一精度（fp16）**、**不量化**的条件下，测 1.5B 与 7B 两个模型的
$R^\star=s_\kappa/t^{re}$，并与 CPU 上已有的 0.5B/1.5B 结果交叉，从而把**设备效应**与**规模效应**分开。

---

## 1. 要决定的三件事

| # | 命题 | 现有证据 | 本实验的作用 |
|---|---|---|---|
| P1 | $R^\star$ 由设备决定（$\propto 1/t^{re}$） | CPU 上 0.5B→1.5B 同带（64–83 / 57–68 Mbps） | **1.5B 在 CPU 与 GPU 都有** → 纯设备效应 |
| P2 | $R^\star$ 对模型规模近似不变 | 仅 CPU 两点 | **1.5B 与 7B 同在 GPU** → 纯规模效应 |
| P3 | GPU 上 $R^\star$ 到 Gbps 量级 | 仅有 FLOPs 外推（论文已标注"未测量"） | 直接测量，替换外推 |

---

## 2. 设计

| 模型（Qwen2.5-Instruct） | CPU（已有） | GPU（本次） |
|---|---|---|
| 0.5B | ✅ 6 个长度 | （可选，见 §5） |
| **1.5B** | ✅ 4 个长度 | **必跑** ← 重叠点 |
| **7B** | — | **必跑** ← 审稿人点名 |

**1.5B 是唯一的重叠点**：没有它，CPU→GPU 的差距里分不出"设备"和"规模"。
**7B 是审稿人点名要的规模**，也是把外推变成测量的那一个。

---

## 3. 预注册预测（跑之前写死）

$R^\star = s_\kappa/t^{re}$。对同一模型，GPU 相对 CPU 有两个相反方向的因子：

- $t^{re}$ 变小（GPU 快）→ $R^\star$ **升**
- **$s_\kappa$ 减半**（CPU 上跑 fp32=4 字节，GPU 上 fp16=2 字节）→ $R^\star$ **降一半**

所以

$$\frac{R^\star_{\rm GPU}}{R^\star_{\rm CPU}} \approx \frac{\text{speedup}}{2}$$

**预测表**（speedup = CPU 的 $t^{re}$ / GPU 的 $t^{re}$，取 20–50×）：

| 模型 | CPU 实测 $R^\star$ | GPU 预测 $R^\star$ |
|---|---|---|
| 1.5B | 57–68 Mbps | **0.6 – 1.7 Gbps** |
| 7B | — | **0.3 – 0.8 Gbps** |

**7B 的预测低于 1.5B**，这不是随手写的。定标量是每个 token 的 KV 字节与 FLOPs 之比：

| 模型 | 层 | KV 头 | head_dim | KV/token (kB, 十进制) | FLOPs/token | KV bytes / FLOP |
|---|---|---|---|---|---|---|
| 0.5B | 24 | 2 | 64 | 12.3 | 0.98 G | 1.25e-5 |
| 1.5B | 28 | 2 | 128 | 28.7 | 3.08 G | 9.3e-6 |
| 7B | 28 | 4 | 128 | 57.3 | 15.2 G | **3.8e-6** |

预测 7B/1.5B 的 $R^\star$ 比 ≈ **0.4**。CPU 上 0.5B/1.5B 的实测比 73.5/57.2 = 1.29，与上表 1.25/9.3 = 1.34 吻合——**所以这个量标是有效的**。

> **判定规则（写死）**：
> - 若 1.5B 的 GPU/CPU 比值落在 speedup/2 的 **±40%** 内 → P1 成立。
> - 若 7B/1.5B 在 GPU 上落在 **0.25–0.6** → P2 以"$R^\star$ 随 KV-per-FLOP 变化"的精确形式成立；
>   若落在 **0.8–1.2** → 更接近"规模无关"的弱形式。
> - 若 $R^\star$ 落在 **0.3–2 Gbps** → P3 成立，论文的外推换成测量。
> - 若超出上述任一区间，**如实报告并修正论文里的解释**，不改数据。

---

## 4. 环境

```bash
python -m venv kv && source kv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.44.2 safetensors==0.4.5
```

验证：

```bash
python -c "import torch,transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
```
必须 `True`。**transformers 钉在 4.44.2**，与已跑的 CPU 数据同版本，否则 cache 对象的行为可能变。

模型（**fp16，禁止 4-bit/8-bit**）：

```bash
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir ./qwen1.5b
huggingface-cli download Qwen/Qwen2.5-7B-Instruct   --local-dir ./qwen7b
```

显存：1.5B 约 5 GB，7B 约 20 GB（4096 token 时）。**7B 需要 ≥24 GB 的卡**；若只有 16 GB，
把 `--lengths` 降到 `256,512,1024`，**不要改精度**。

---

## 5. 步骤

**Step 0｜先诊断，再跑**
```bash
python diagnose_kv.py ./qwen1.5b 256
```
看最后那个 ratio。**必须 ≈1**（见 §8 的判定）。不通过就先停。

**Step 1｜扫长度**
```bash
python kv_handover.py --model ./qwen1.5b --device cuda \
    --lengths 256,512,1024,2048 --repeats 3 --out out

python kv_handover.py --model ./qwen7b --device cuda \
    --lengths 256,512,1024,2048,4096 --repeats 3 --out out
```

**Step 2｜（可选，约 3 分钟）第三个规模点**
```bash
python kv_handover.py --model ./qwen0.5b --device cuda \
    --lengths 256,512,1024,2048 --repeats 3 --out out
```
0.5B 在 CPU 上也有——加上它，GPU 的规模轴变成三点（0.5/1.5/7）。**性价比高，建议跑。**

**Step 3｜自检**
每个 CSV 里 `kv_bytes` 必须等于 `kv_bytes_analytic`。**逐字节相等，不是近似。**

---

## 6. 参数为什么这样选

| 参数 | 取值 | 理由 |
|---|---|---|
| 精度 | fp16 | 与 CPU 的 fp32 差一个 dtype，这是**已知且必须写明**的项（§3 已计入预测） |
| 量化 | 无 | 量化会改 kernel 和吞吐，新点与 CPU 点不可比 |
| batch | 1 | 与 CPU 一致；批处理会改变算术强度 |
| repeats | 3（CPU 用了 2） | GPU 计时抖动大，取中位数 |
| lengths | 256–4096 | 与 CPU 的重叠；上界受显存限制 |
| `--device cuda` | | 脚本自动选 fp16x |

**关于实际 token 数**：脚本按字符截断再按 token 截断,
`--lengths 256` 实测得到约 **214 token**（0.84×）。**以 CSV 的 `tokens` 列为准**，不要用命令行参数当真实长度。

---

## 7. 记录与回传

回传：`out/` 下每个模型一个 CSV + 下面三行。

```
GPU:          nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
torch:        x.y.z+cu124
transformers: 4.44.2
```

CSV 七列，每行一个长度：
`tokens, kv_bytes, kv_bytes_analytic, t_re_s, R_star_mbps, R_star_serial_mbps, token_overhead_pct`

**不要改脚本**。如果必须改（例如 OOM 降到 1024），在回传时写明改了什么——见 §10。

---

## 8. 失败模式与处置

| 症状 | 最可能原因 | 处置 |
|---|---|---|
| ratio ≈ 0 | cache API 变了（新版 `DynamicCache.layers`） | 贴 `diagnose_kv.py` 输出，我改读取逻辑 |
| ratio ≈ 0.5 / 0.25 | KV 被量化或 dtype 不是 fp16 | 检查 `model dtype` 行；不要用 `torch_dtype=auto` |
| ratio <1 且随 L 变小 | 滑动窗口 | 检查 `sliding window` 行；解析式要纳入窗口 |
| ratio ≈ 1/TP | 张量并行 | 单卡跑；不要 `device_map=auto` 分片 |
| CUDA OOM（7B, 4096） | 显存 | 降 `--lengths`，**不要降精度** |
| 计时抖动大（repeats 之间差 >20%） | 冷启动/功耗墙 | 跑前空转 30 s 预热；repeats 提高 |
| `kv_bytes` 与解析不等但在 1% 内 | 浮点/对齐 | 记录，可接受；**超过 1% 就按上表排查** |

---

## 9. 时间预算

| 步骤 | 时长 |
|---|---|
| 装环境 | 10 min |
| 下权重（1.5B 3 GB + 7B 15 GB） | 10–30 min（看带宽；国内用 ModelScope 更快） |
| diagnose | 2 min |
| 1.5B 扫描 | 2–5 min |
| 7B 扫描 | 5–10 min |
| 0.5B（可选） | 2 min |
| **合计** | **约 30–60 min** |

---

## 10. 变更记录（跑的时候填）

| 项 | 计划 | 实际 | 原因 |
|---|---|---|---|
| GPU | ≥24 GB | | |
| lengths | 256–4096 | | |
| repeats | 3 | | |
| 其它改动 | — | | |

**任何偏离都要记一行**。写进论文时，偏离是"限制"而不是"错误"——但**没记下来的偏离是不可接受的**。

---

## 11. 结果会怎样进论文

| 结果 | 论文改动 |
|---|---|
| 1.5B GPU 落在预测区间 | §VI-K 那句 "we have not run it" 换成实测；Table VI 加行；Fig 14 加曲线 |
| 7B/1.5B ≈ 0.4 | §VI-K 的 "scale-free" 改成更精确的：**$R^\star$ 随 KV-per-FLOP 变化** |
| 7B/1.5B ≈ 1 | 保留 "scale-free" 的弱形式，并注明 |
| 全部落在 Gbps | 结论改写为"现代加速器上传 token 重算更便宜，cache 不是该搬的东西" |
| 全部落在几百 Mbps | 论文对 GPU 的叙述需要下调，但主结论（崩塌、判据）不动 |

**主结论（崩塌、可行性判据）不依赖这些数字**——它们只影响 §VI-K 那一节的表述强度。
