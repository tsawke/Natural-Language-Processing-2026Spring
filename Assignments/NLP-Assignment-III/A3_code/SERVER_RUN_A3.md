# A3 Server Run Guide

这份指南已经按最新 A3 要求和最新 [Cluster-GuideBook.md](d:/workspace/Natural-Language-Processing-2026Spring/Cluster-GuideBook.md) 重新整理，默认工作目录统一为 `~/nlp-a3-work/`。

当前正式目标是：

- 完整跑完 `1 epoch`
- 最终 `val_loss < 5.0`
- `100M tokens` 只作为经验参考，不再硬性要求你必须停在某个固定 `global_step`

## 1. 先说结论

你当前已经实际验证过的可登录平台是 **集群 2**。  
如果后续管理员确认你的账号也能登录 **集群 1**，那正式训练再优先切到集群 1。

也就是说，当前最稳的执行策略是：

1. 默认先用 **集群 2** 跑完整流程
2. 如果后续确认 **集群 1** 账号已开通，再迁移到集群 1 的 `cpu + a100` 组合

如果你的账号能正常登录并提交 **集群 1**，那我建议：

1. 正式训练优先用 **集群 1**
2. 抽取任务用 **集群 1 的 `cpu` 队列**
3. 训练任务用 **集群 1 的 `a100` 队列**
4. 集群 2 作为 fallback 和临时调试平台

原因很直接：

- 集群 1 有独立 `cpu` 队列，抽取数据不需要挤 GPU 队列
- 集群 1 的 `a100` 队列上限更宽，guidebook 标的是最长 `6` 天
- 集群 1 的 A100 资源规模更大，更适合你这次正式 1 epoch 训练
- 集群 2 更适合交互式调试，因为支持 `srun` / `salloc`

如果你只图“最终这次作业尽快稳稳跑完”，推荐策略就是：

- 集群 1：做正式 extraction + final pretrain
- 集群 2：只在你需要交互式探测时再用

## 2. 你现在已经准备好的内容

这部分已经完成，不需要在 server 上重做：

- 抽取脚本：`extract_wikizh.py`
- tokenizer 训练脚本：`train_tokenizer_from_scratch.py`
- tokenizer 比较脚本：`compare_tokenizers.py`
- 流式数据集与训练脚本：`utils.py`、`run_pretrain.py`
- 已训练好的 tokenizer：
  - `a3_outputs/wikizh_tokenizer_bytelevel_52000.json`
  - `a3_outputs/tokenizer_stats.json`
- 已整理好的 server 脚本和 `sbatch` 文件

尤其是 tokenizer 这一步，本地已经跑完了：

- `vocab_size = 52000`
- 抽取文件数 `1274`
- 全语料 token 总数 `269,978,452`

所以 server 上不需要再重跑 tokenizer。  
server 端真正需要做的只有两件事：

1. 抽取 `wiki_zh_2019.zip`
2. 跑正式 `1 epoch` 预训练

## 3. 集群信息

你的账号是：

- 用户名：`cseREDACTED`
- SSH 端口：`10022`

出于安全原因，密码不写进仓库。登录时手动输入即可。

### 3.1 集群 1

登录节点：

- `172.18.34.17`
- `172.18.34.18`
- `172.18.34.23`

与你这次最相关的队列：

- `cpu` / `cpu`
- `a100` / `a100`
- `titan` / `titan`
- `v100` / `dcgpu`
- `l40s` / `dcgpu`

### 3.2 集群 2

登录节点：

- `172.18.34.25`
- `172.18.34.26`

与你这次最相关的队列：

- `a100`
- `titan`
- `rtx2080ti`
- `gpulab01`
- guidebook 里还出现了 `l40`

说明页面：

- `http://172.18.34.4/`

## 4. 本地打包与上传

### 4.1 生成上传目录

在 Windows PowerShell 里执行：

```powershell
Set-Location 'D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code'
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File '.\prepare_server_bundle.ps1'
```

会生成：

```text
D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work
```

### 4.2 推荐上传命令

Windows `scp.exe` 在目录上传时容易因为相对路径和 SFTP canonicalization 出问题，所以这里统一建议：

- 使用绝对本地路径
- 加 `-O`

上传到集群 1：

```powershell
scp -O -P 10022 -r "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work" cseREDACTED@172.18.34.17:~/
```

如果 `.17` 不通，就试：

```powershell
scp -O -P 10022 -r "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work" cseREDACTED@172.18.34.18:~/
```

上传到集群 2：

```powershell
scp -O -P 10022 -r "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work" cseREDACTED@172.18.34.25:~/
```

如果你在集群 1 上看到的是：

```text
Permission denied (publickey,gssapi-keyex,gssapi-with-mic,password)
```

那说明当前失败点不是主机指纹，也不是 `scp` 路径，而是**账号认证本身没有通过**。  
这通常意味着：

- 该账号当前只开通了集群 2
- 或者集群 1 与集群 2 不是同一套账号权限
- 或者密码并不是这台登录节点对应的密码

## 5. 登录后先做的检查

登录示例：

```bash
ssh -p 10022 cseREDACTED@172.18.34.17
```

或：

```bash
ssh -p 10022 cseREDACTED@172.18.34.25
```

进入后先确认目录：

```bash
cd ~/nlp-a3-work
pwd
ls
```

再看队列情况：

```bash
sinfo -s
squeue -u cseREDACTED
```

如果你要确认某个队列是否真的可用，再看：

```bash
scontrol show partition a100
scontrol show partition titan
```

## 6. 环境准备

建议单独建一个环境：

```bash
conda create -n nlp-a3 python=3.10 -y
source activate nlp-a3
```

PyTorch 安装建议优先按机器 CUDA 版本走官方命令。如果你想先用最稳的通用方案，可以先试：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install tokenizers tiktoken transformers matplotlib
```

环境装好后先自检：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device_0:", torch.cuda.get_device_name(0))
    print("memory_gb:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))
PY
```

如果这里 `cuda_available` 是 `False`，先不要提交长任务，先把环境修好。

### 6.1 已知坑：`iJIT_NotifyEvent`

如果你在提交训练后，日志里看到类似：

```text
ImportError: .../libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent
```

这不是 GPU 坏了，也不是 Slurm 没分到卡，而是当前 `torch` 运行环境和 Intel MKL / OpenMP 组合有冲突，导致 `torch import` 在启动阶段就失败。

先尝试原地修复：

```bash
source activate nlp-a3
conda install -y -c conda-forge "mkl<2024.1" "intel-openmp<2024.1"
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_0:", torch.cuda.get_device_name(0))
PY
```

如果这一步报包找不到，或者修完后 `import torch` 还是失败，那就不要继续纠缠旧环境，最稳妥的方式是直接重建一个干净环境。

最简单有两种做法：

- 方案 A：删除旧 `nlp-a3`，然后按同名重建
- 方案 B：新建一个比如 `nlp-a3-fix` 的环境，然后提交任务时带上 `CONDA_ENV_NAME=nlp-a3-fix`

下面先给最稳的方案 A。

```bash
conda deactivate
conda remove -n nlp-a3 --all -y
conda create -n nlp-a3 python=3.10 -y
source activate nlp-a3
pip install --upgrade pip
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir tokenizers tiktoken transformers matplotlib
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_0:", torch.cuda.get_device_name(0))
PY
```

如果你更想保留旧环境，可以走方案 B：

```bash
conda create -n nlp-a3-fix python=3.10 -y
source activate nlp-a3-fix
pip install --upgrade pip
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir tokenizers tiktoken transformers matplotlib
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device_0:", torch.cuda.get_device_name(0))
PY
```

当前脚本已经支持通过环境变量切换 conda 环境名，例如：

```bash
cd ~/nlp-a3-work
CONDA_ENV_NAME=nlp-a3-fix BATCH_SIZE=2 NUM_WORKERS=4 sbatch submit_a3_pretrain_titan.sbatch
```

只有当这段测试通过后，再重新提交训练任务。

## 7. 集群 1 正式运行方案

这是我最推荐的主路线。

### 7.1 抽取任务

脚本：

- `submit_a3_extract_cluster1_cpu.sbatch`

提交命令：

```bash
cd ~/nlp-a3-work
sbatch submit_a3_extract_cluster1_cpu.sbatch
```

查看状态：

```bash
squeue -u cseREDACTED
tail -f a3_extract_cluster1.<jobid>.out
```

抽取完成后检查：

```bash
cd ~/nlp-a3-work
cat a3_outputs/extraction_summary.json
```

### 7.2 先做 A100 probe

脚本：

- `submit_a3_probe_cluster1_a100.sbatch`

默认会用：

- `BATCH_SIZE=4`
- `NUM_WORKERS=8`
- `max_steps=2`

先跑默认 probe：

```bash
cd ~/nlp-a3-work
sbatch submit_a3_probe_cluster1_a100.sbatch
```

如果你想直接试更激进一点的 batch：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=8 NUM_WORKERS=8 sbatch submit_a3_probe_cluster1_a100.sbatch
```

查看 probe 日志：

```bash
tail -f a3_probe_cluster1_a100.<jobid>.out
```

### 7.3 正式 1 epoch 训练

脚本：

- `submit_a3_pretrain_cluster1_a100.sbatch`

如果 `bs=4` probe 稳定，就先这样提：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=4 NUM_WORKERS=8 sbatch submit_a3_pretrain_cluster1_a100.sbatch
```

如果 `bs=8` probe 也稳定，而且显存明显宽裕，再提：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=8 NUM_WORKERS=8 sbatch submit_a3_pretrain_cluster1_a100.sbatch
```

我建议正式跑的时候按下面顺序试：

1. 先 probe `bs=4`
2. 再 probe `bs=8`
3. `bs=8` 稳就正式跑 `8`
4. `bs=8` 不稳就正式跑 `4`

## 8. 集群 2 fallback 方案

如果你的账号实际上只能稳定用集群 2，那就走这一套。

### 8.1 为什么你之前会报 `invalid partition specified: cpu`

因为集群 2 没有独立的 `cpu` partition。  
所以 `submit_a3_extract_cpu.sbatch` 已经改成了：

- `--partition=titan`
- `--qos=titan`
- 不申请 GPU

它本质上是一个“跑在可用计算节点上的 CPU-only 抽取任务”。

### 8.2 集群 2 抽取

```bash
cd ~/nlp-a3-work
sbatch submit_a3_extract_cpu.sbatch
```

### 8.3 集群 2 训练

如果只能用 Titan，推荐：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=2 NUM_WORKERS=4 sbatch submit_a3_pretrain_titan.sbatch
```

如果集群 2 的 `a100` 当时可用，也可以直接覆盖队列参数：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=4 NUM_WORKERS=8 sbatch -p a100 --qos=a100 submit_a3_pretrain_titan.sbatch
```

如果你想在集群 2 上先交互式试一下：

```bash
srun --pty -p a100 --qos a100 --gres=gpu:1 -n1 -c16 bash
```

## 9. 如何确保“更快、更高效”

### 9.1 GPU 选择顺序

对这次 A3，推荐优先级：

1. `a100`
2. `l40` / `l40s`
3. `titan`
4. `rtx2080ti`
5. `gpulab01`

### 9.2 不要申请多卡

当前 A3 代码没有做 DDP 或多卡并行，所以：

- 申请多张 GPU 不会自动加速
- 只会浪费资源

正式任务保持：

- `--gres=gpu:1`

### 9.3 batch size 建议

- A100：先试 `4`，再试 `8`
- Titan：默认 `2`
- `num_workers` 不要盲目开太大
- A100 推荐 `8`
- Titan 推荐 `4`

### 9.4 为什么 tokenizer 训练时 GPU 占用很低

这一步本来就主要是：

- 读磁盘
- 做 CPU 侧文本预处理
- Rust / CPU 侧 BPE 统计与 merge

所以 tokenizer 训练几乎不吃 GPU，这是正常现象，不是代码没调用 CUDA。  
真正会稳定吃 GPU 的阶段是 `run_pretrain.py` 的模型训练。

## 10. 训练产物位置

集群 1 正式训练默认输出到：

- `a3_outputs/pretrain_cluster1_a100_bs4`
- 或 `a3_outputs/pretrain_cluster1_a100_bs8`

集群 2 默认输出到：

- `a3_outputs/pretrain_server_1epoch_bs2`
- 或你通过环境变量改掉后的对应目录

关键文件包括：

- `model_final.pth`
- `training_summary.json`
- `loss.pdf`
- `checkpoint_final.pt`

## 11. 日志与结果下载

查看自己任务：

```bash
squeue -u cseREDACTED
```

查看训练日志：

```bash
tail -f a3_pretrain_cluster1_a100.<jobid>.out
```

或：

```bash
tail -f a3_pretrain.<jobid>.out
```

下载结果回本地示例：

```powershell
scp -O -P 10022 -r cseREDACTED@172.18.34.17:~/nlp-a3-work/a3_outputs/pretrain_cluster1_a100_bs4 "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\a3_outputs\"
```

如果正式跑的是 `bs8` 或集群 2 的别的输出目录，把路径改掉即可。

## 12. 最终推荐执行顺序

最推荐你现在这样做：

1. 用集群 1 登录并上传 `~/nlp-a3-work`
2. 建 `nlp-a3` 环境并确认 `torch.cuda.is_available() == True`
3. 提交 `submit_a3_extract_cluster1_cpu.sbatch`
4. 提交 `submit_a3_probe_cluster1_a100.sbatch`
5. 如果 `bs=8` 稳，就正式跑 `BATCH_SIZE=8`
6. 如果 `bs=8` 不稳，就正式跑 `BATCH_SIZE=4`
7. 训练完成后下载 `model_final.pth`、`training_summary.json`、`loss.pdf`

如果集群 1 登录不了，再退回集群 2，用：

- 抽取：`submit_a3_extract_cpu.sbatch`
- 训练：`submit_a3_pretrain_titan.sbatch`

## 13. 集群使用规范

最后再强调一下 guidebook 和管理员要求：

- 不运行代码时不要占用 GPU
- 不安装与课程和科研无关的软件
- 不安装内网穿透软件
- 集群不负责长期保管你的结果，重要产物要及时下回本地
