# 江西计算中心：7B KV-cache 实验操作手册

依据《江西计算中心超算集群普通用户操作手册》。**先读第 0 节**。

---

## 0. 最重要的发现：手册里没有 GPU

手册列了 7 个队列，全部只写了**单节点核数**，没有显存、没有 CUDA、没有 GPU 模块：

| 队列 | 单节点核数 | 手册里给的内存 |
|---|---|---|
| cu | 24 | — |
| short | 32 | — |
| thr | 32 | — |
| four | 40 | — |
| fivel | 128 | 256 G（12 节点） |
| fives | 128 | 256 G（33 节点） |
| six | 128 | — |

**所以有两种可能**，必须先分清，再决定跑法：

- **有 GPU 节点**（手册没写，或你需要单独申请）→ 走 §4 的 GPU 分支，这是论文最想要的
- **只有 CPU 节点** → 走 §5 的 CPU 分支，**仍然有价值**：7B 是 CPU 规模轴的第三个点

**第一步永远是跑 `PROBE.sh`**，把输出贴回来。

---

## 1. 登录（手册 §连接集群）

- 需要先连 **VPN**（见 VPN 操作手册）
- SSH：`172.16.0.221` 或 `172.16.0.167`，端口 `22`
- 系统 **CentOS 7**，登录节点 `ln01` / `ln02`
- 工具：Xshell（字符）/ Xmanager / MobaXterm 均可
- 首次登录后改密码：`yppasswd`

---

## 2. 上传文件（手册 §XFTP）

把下面这些传到家目录（用 Xftp，右键 → upload）：

```
e4/kv_handover.py
e4/diagnose_kv.py
e4/cluster_7b/PROBE.sh
e4/cluster_7b/cogho7b_cpu.pbs
e4/cluster_7b/cogho7b_gpu.pbs
```

保持目录结构：`~/cogho/e4/kv_handover.py` 这样（PBS 脚本里的 `e4/kv_handover.py`
是相对 `$PBS_O_WORKDIR` 的）。

---

## 3. 登录节点上先探测环境

```bash
cd ~/cogho
bash e4/cluster_7b/PROBE.sh | tee probe.txt
```

**把 `probe.txt` 发我。** 它会回答四件事：

1. 有没有 GPU 节点（`pbsnodes -a | grep -i gpu`）
2. 有没有可用的 python ≥ 3.8（`module av`、`python3 -V`）
3. **登录节点能不能上网**（能不能直接下模型和 pip 装包）
4. 家目录空间够不够（7B 权重 15 GB）

---

## 4. 环境（CentOS 7 需要注意）

**系统自带 python 很可能是 3.6 或 2.7，装不了 transformers 4.44.2（要 ≥3.8）。**

```bash
# 如果 module av 里有 Python/3.10 之类的，直接 module load 它，跳过下面
# 否则装 miniconda：
wget https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
$HOME/miniconda3/bin/conda create -y -n cogho python=3.10
$HOME/miniconda3/bin/conda activate cogho
```

装依赖（**CPU 版 torch 就够**；只有 GPU 分支才需要 CUDA 版）：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.44.2 safetensors==0.4.5
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

> 如果 pip 报 `manylinux_2_28` 不兼容（CentOS 7 的 glibc 是 2.17），改用
> `conda install pytorch transformers -c conda-forge`——conda 会带自己的兼容库。

---

## 5. 模型（关键：计算节点一般不能上网）

**在登录节点上下载**（登录节点能上网时）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p $HOME/models
huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
    --local-dir $HOME/models/Qwen2.5-7B-Instruct
```

或 ModelScope：

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-7B-Instruct \
    --local_dir $HOME/models/Qwen2.5-7B-Instruct
```

**如果登录节点也不能上网**：只能本地下好再传。
- 在本机 `huggingface-cli download` 下到本地目录
- 用 Xftp 上传（15.2 GB，VPN 速度决定时长）
- **必须整个目录结构一起传**（config.json / tokenizer / model.safetensors）

**GPU 分支还要多一个 1.5B**（`Qwen2.5-1.5B-Instruct`，3 GB）——用来做同卡锚点。

---

## 6. 提交作业

```bash
cd ~/cogho
qsub e4/cluster_7b/cogho7b_cpu.pbs     # 或 cogho7b_gpu.pbs
qstat                                    # Q=排队 R=运行 C=结束
qdel <jobid>                             # 删
```

**PBS 脚本里已经写好的、不要改的：**

| 指令 | 为什么 |
|---|---|
| `#PBS -q fives` | 128 核、256 G 内存的队列 |
| `#PBS -l nodes=1:ppn=128` | **ppn 必须和队列核数一致**，手册明写，否则无法计算 |
| `#PBS -V` | **必须保留**——把 conda 环境带到计算节点 |
| `cd $PBS_O_WORKDIR` | 进入脚本所在目录 |

跑完的日志在 `cogho7b.out`，CSV 在 `~/cogho_out/cpu7b/`（或 `gpu7b/`）。

---

## 7. 预期结果（用来判断跑得对不对）

**如果只有 CPU（fp32），7B 的 $R^\star$ 预测约 25–30 Mbps**，在 1711 token 处。
依据：本地 CPU 上 1.5B 是 68.3 Mbps，而 7B 的 KV-per-FLOP 是它的 0.40 倍，
CPU 上大模型的算力效率还略高一些。

**如果 7B 的 $t^{re}$ 在 1711 token 处超过约 2 分钟，或 $R^\star$ 远低于 15 Mbps**，
说明要么线程数没给够（检查 `OMP_NUM_THREADS`），要么内存不够在换页。

**如果是 GPU**：见 `PLAN_7B.md`——先看同卡 1.5B，再乘以 0.38–0.52。

---

## 8. 回传

```bash
~/cogho_out/cpu7b/kv_Qwen2.5-7B-Instruct.csv      # 或 gpu7b/
cogho7b.out                                        # 整个日志
probe.txt
```

外加：

```
GPU/CPU :   nvidia-smi 的输出，或 lscpu | head -20
torch   :
transformers :
```

---

## 9. 两种结果对论文的意义

| 结果 | 论文改动 |
|---|---|
| **有 GPU**，7B 落在预测区间 | 删掉 "the 7B point is still missing"，Table VI 加 7B GPU 行，Fig 14 加第三条 GPU 曲线 |
| **只有 CPU**，7B 落在 25–30 Mbps | 仍删掉 "7B still missing"（改为"7B 在 CPU 上实测；GPU 上受显存限制未测"）；CPU 规模轴从两点变三点，**"scale-free" 得到第三个规模点的检验** |

---

## 10. 如果你现在就在登录节点上

按顺序复制：

```bash
cd ~/cogho
bash e4/cluster_7b/PROBE.sh | tee probe.txt
# 把 probe.txt 发回来，我来判断走哪个分支
```
