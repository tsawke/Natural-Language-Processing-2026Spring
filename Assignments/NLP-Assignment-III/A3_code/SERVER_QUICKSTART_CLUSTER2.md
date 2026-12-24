# A3 Cluster2 Quickstart

这份 quickstart 默认走你当前已经验证可登录的 **集群 2**：

- 登录节点：`172.18.34.25`
- 备用节点：`172.18.34.26`
- SSH 端口：`10022`
- 远端工作目录：`~/nlp-a3-work`

适用场景：

- 重新上传最新版 A3 bundle
- 在 server 上重建干净 `nlp-a3` 环境
- 提交 extraction
- 提交正式 pretrain
- 监控日志和下载结果

## 1. Windows 本地：重新打包最新版

```powershell
Set-Location 'D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code'
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File '.\prepare_server_bundle.ps1'
```

## 2. Windows 本地：上传到集群 2

```powershell
scp -O -P 10022 -r "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work" cseREDACTED@172.18.34.25:~/
```

如果 `.25` 连不上，就改成：

```powershell
scp -O -P 10022 -r "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\nlp-a3-work" cseREDACTED@172.18.34.26:~/
```

## 3. Linux server：登录

```bash
ssh -p 10022 cseREDACTED@172.18.34.25
```

## 4. Linux server：进入目录并检查文件

```bash
cd ~/nlp-a3-work
pwd
ls
```

## 5. Linux server：重建干净的 `nlp-a3` 环境

如果你之前遇到过 `iJIT_NotifyEvent` 的 torch 导入错误，最稳的方式就是直接重建同名环境：

```bash
conda deactivate || true
conda remove -n nlp-a3 --all -y || true
conda create -n nlp-a3 python=3.10 -y
source activate nlp-a3
pip install --upgrade pip
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir tokenizers tiktoken transformers matplotlib
```

## 6. Linux server：先做环境自检

```bash
cd ~/nlp-a3-work
source activate nlp-a3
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

只有当这里能正常 `import torch`，并且 `cuda_available: True` 时，再继续下面步骤。

## 7. Linux server：提交 extraction

集群 2 没有独立 `cpu` partition，所以这个脚本会默认提交到 `titan` 队列，但不申请 GPU。

```bash
cd ~/nlp-a3-work
sbatch submit_a3_extract_cpu.sbatch
```

查队列：

```bash
squeue -u cseREDACTED
```

假设返回的 job id 是 `12345`，看日志：

```bash
tail -f a3_extract.12345.out
```

抽取完成后检查：

```bash
cd ~/nlp-a3-work
cat a3_outputs/extraction_summary.json
ls data/wiki_zh_extracted | head
```

## 8. Linux server：正式 pretrain，先走最稳的 Titan

默认推荐：

```bash
cd ~/nlp-a3-work
BATCH_SIZE=2 NUM_WORKERS=4 sbatch submit_a3_pretrain_titan.sbatch
```

如果你想显式指定环境名，也可以：

```bash
cd ~/nlp-a3-work
CONDA_ENV_NAME=nlp-a3 BATCH_SIZE=2 NUM_WORKERS=4 sbatch submit_a3_pretrain_titan.sbatch
```

## 9. Linux server：如果 cluster2 的 `a100` 对你可用

如果你确认 cluster2 的 `a100` 可以提交，并且队列没有排太久，可以直接覆盖提交参数：

```bash
cd ~/nlp-a3-work
CONDA_ENV_NAME=nlp-a3 BATCH_SIZE=4 NUM_WORKERS=8 sbatch -p a100 --qos=a100 submit_a3_pretrain_titan.sbatch
```

如果你只想先试一小段，也可以先做交互式 probe：

```bash
srun --pty -p a100 --qos a100 --gres=gpu:1 -n1 -c8 -t 00:10:00 bash
```

进入计算节点后：

```bash
cd ~/nlp-a3-work
source activate nlp-a3
nvidia-smi
python -u run_pretrain.py \
  --data_file data/wiki_zh_extracted \
  --tokenizer a3_outputs/wikizh_tokenizer_bytelevel_52000.json \
  --vocab_size 52000 \
  --output_dir a3_outputs/probe_a100_bs4 \
  --batch_size 4 \
  --n_epochs 1 \
  --full_epochs_only \
  --train_ratio 0.9 \
  --lr 1e-4 \
  --eval_freq 1 \
  --eval_iter 1 \
  --save_ckpt_freq 100 \
  --target_tokens 100000000 \
  --max_steps 2 \
  --num_workers 8 \
  --log_interval 1
```

## 10. Linux server：监控正式训练

先查 job：

```bash
squeue -u cseREDACTED
```

假设返回的训练 job id 是 `12346`，看标准输出：

```bash
tail -f a3_pretrain.12346.out
```

如果报错，再看错误输出：

```bash
tail -f a3_pretrain.12346.err
```

训练完成后，主要结果一般在：

- `a3_outputs/pretrain_server_1epoch_bs2`
- 或者你覆盖过 batch size 后的对应目录

重点文件：

- `model_final.pth`
- `training_summary.json`
- `loss.pdf`
- `checkpoint_final.pt`

## 11. Windows 本地：下载结果

如果你在 Titan 上默认跑的是 `bs2`，下载命令可以直接用：

```powershell
scp -O -P 10022 -r cseREDACTED@172.18.34.25:~/nlp-a3-work/a3_outputs/pretrain_server_1epoch_bs2 "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-III\A3_code\a3_outputs\"
```

如果正式跑的是别的输出目录，把路径名改掉即可。
