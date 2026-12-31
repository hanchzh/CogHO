# 江西计算中心：7B 实测结果（2026-12-25）

## 账户与机器

| 项 | 值 |
|---|---|
| 登录节点 | `ln01`（172.16.0.221，SSH 22，需 VPN） |
| 家目录 | `/public/jxsl_hcz`（`/public` 剩 64 TB） |
| 系统 | CentOS 7.5，登录节点 python 3.6.8 |
| 队列 | cu(24) short(32) thr(32) four(40) fivel(128) fives(128) six(128) |
| 计算节点 | fives 队列 128 核 / 256 GB |

## 环境

- 已有 conda 环境 `/public/jxsl_hcz/envs/llmpot`：**Python 3.11.13 + torch 2.2.0+cpu**
- 补装：`transformers 4.44.2`、`numpy 1.26.4`、`safetensors`、`tokenizers`（清华源 22 MB/s）
- 模型（ModelScope，34 MB/s）：0.5B / 1.5B / 7B，全部在 `/public/jxsl_hcz/models/`
  - 7B 是 4 个 shard，index 的 total_size = 15,231,233,024，已校验

## GPU：有节点但不可用

- `pbsnodes` 显示有一台 **gpu01**：16 核、64 GB 内存、**4 张 GPU**，platform = **gpupar**
- 但 **没有任何可见队列用 `gpupar`**（`qstat -Qf` 逐队列查过）
- 用 `-l nodes=gpu01` 提交到 cu / short / four 时，作业被接受但永不可运行：
  `comment = Can Never Run: Insufficient amount of resource: host (gpu01 != cu...)`
- 唯一用 `acl_users` 受限的队列是 `gjcxyjy_par`，与本账户无关
- **结论**：本账号无 GPU 队列权限。要用 gpu01，需向计算中心申请该节点的队列权限。

## 实测结果（fives，1 节点 128 核，fp32 KV）

两次独立运行（repeats=3 与 repeats=5）：

| 模型 | L | KV (MiB) | t_re (ms) | R* (Mbps) |
|---|---|---|---|---|
| 0.5B | 1711 | 40.10 | 2042–2339 | 144–165 |
| 1.5B | 1711 | 93.57 | 4000–4637 | 169–196 |
| 7B | 214 | 23.41 | 3469–3481 | 56–57 |
| 7B | 856 | 93.62 | 7468–7619 | 103–105 |
| 7B | 1711 | 187.14 | 8060–8356 | 188–195 |
| 7B | 3423 | 374.39 | 18878–20083 | 156–166 |

- 7B 两次运行相差 **±6%**（稳定）；0.5B/1.5B 抖动达 **±40%**（prefill 太短，线程/频率噪声主导）
- 1711 token：三个规模落在 **144–196 Mbps**，15 倍参数跨度内 1.4 倍散度 → 近似 scale-free
- 214 token：7B 只有 56 Mbps，0.5B 106 Mbps → 短上下文不满足
- 达成算力：1711 token 处 0.5B 0.82、1.5B 1.32、7B **3.12 TFLOPS**（大矩阵更能用满 128 核）

## 与预测的偏差（重要）

原预测：7B/1.5B ≈ 0.38–0.52（假设有效算力与 1.5B 相同）。
**实测 1711 token 处为 0.96**。原因是有效算力随模型增大（1.32 → 3.12 TFLOPS），
抵消了 KV-per-FLOP 的下降。正确标度律：

    R* ∝ (KV per FLOP) × (achieved TFLOPS)

所以“规模无关”是**近似**，长上下文成立、短上下文不成立。论文已按此改写。

## 文件

- 结果：`e4/out/cluster_cpu*/kv_Qwen2.5-{0.5B,1.5B,7B}-Instruct.csv`
- 作业日志：`e4/out/cluster_cpu*/cogho_cpu*.out`
- 提交脚本：`e4/cluster_7b/cogho_cpu_cluster.pbs`（repeats=3）、`cogho_cpu_r5.pbs`（repeats=5）
- 作业号：1380019（r3）、1380023（r5）
