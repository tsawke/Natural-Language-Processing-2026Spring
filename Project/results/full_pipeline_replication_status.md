# Full-pipeline 延申复现状态

## 已完成

已在原始线性探测之外，补充实现了一个通用 HuggingFace 版本的近完整 pipeline：

- 脚本：`Project/run_full_pipeline_hf.py`
- 汇总可视化脚本：`Project/plot_full_pipeline_report.py`
- 汇总图：`Project/results/full_pipeline_replication_report.png`
- 汇总 PDF：`Project/results/full_pipeline_replication_report.pdf`

当前已完整跑完两个模型：

| Model | Filter keep | BBox appraisal->emotion | Linear probe | MLP probe | Mean appraisal R2 | Strongest zero | Best patch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-full | 2332/6600, 35.3% | 58.9% | L21, 95.7% | L21, 95.3% | 0.247 | L21, p delta -0.609 | L21, source p gain +0.600 |
| OLMo-2-0425-1B-full | 2901/6600, 44.0% | 52.8% | L14, 96.6% | L13, 95.7% | 0.266 | L13, p delta -0.675 | L13, source p gain +0.745 |

## 已覆盖的 pipeline 部分

通用 HF 版本目前覆盖：

- emotion token logits 和 in-domain filtering
- appraisal-to-emotion black-box classifier
- hidden state extraction
- emotion linear probe
- emotion nonlinear probe
- appraisal regression probe
- zero intervention
- random intervention
- activation patching
- emotion promotion
- simplified appraisal surgery

输出目录：

- `Project/outputs_full_hf/Qwen2.5-0.5B-full`
- `Project/outputs_full_hf/OLMo-2-0425-1B-full`

结果 summary：

- `Project/results/qwen2.5-0.5b-full_full_pipeline_summary.json`
- `Project/results/olmo-2-0425-1b-full_full_pipeline_summary.json`

## 主要观察

两个模型都复现出与 paper 主结论相近的现象：emotion 信息在中后层变得高度线性可分，最佳 linear probe test accuracy 都超过 95%。

Appraisal 也能从 hidden states 中解码，最稳定的是 `pleasantness`、`unpleasantness`、`goal_support`、责任归因相关维度。OLMo-2-1B 的平均 appraisal R2 略高于 Qwen2.5-0.5B。

因果验证方向上，zero intervention 和 activation patching 的最大效果都出现在接近最佳 emotion probe 的层段。也就是说，线性可分的层不只是相关性更强，对输出 emotion logits/probabilities 的影响也更强。

Emotion promotion 能明显提高目标 emotion 的输出概率。例如 Qwen2.5-0.5B 上 `joy`、`fear`、`sadness` 的 best probability delta 都接近或超过 +0.87；OLMo-2-1B 也有类似趋势。

## 与官方 pipeline 的差异

这不是 100% bit-by-bit 官方复现，而是“尽可能完整的通用 HF 复现”。主要差异：

- 官方 repo 针对特定模型类使用 `run_with_cache` / `run_with_hooks`，可以精确 hook 多个位置；当前通用版只使用标准 HuggingFace hidden states 和 PyTorch forward hook。
- 当前 hidden representation 是 final-token 的 decoder block output，最接近官方 hook loc 7；暂未精确实现官方 loc 3 / loc 6。
- Appraisal surgery 当前是基于 appraisal probe weight vector 的简化 steering，不是官方 projection-constrained surgery。
- Attention-weight analysis 还没有实现。
- Open-vocab prediction 已经有 in-domain emotion logits/filtering，但还没有单独整理成 open-vocab 分析表。

## 下一步建议

优先继续跑：

- `Qwen2.5-1.5B-Instruct`
- `Qwen2.5-3B-Instruct`
- `Qwen3-4B-Instruct-2507`

如果时间充足，再跑：

- `SmolLM2-1.7B-Instruct`
- `DeepSeek-R1-Distill-Qwen-1.5B`
- `TinyLlama-1.1B-Chat-v1.0`

报告里可以把当前结果表述为：在两个结构不同的小模型上，线性探测、appraisal probing、intervention、patching 和 representation steering 都支持 paper 的核心机制结论；后续更大模型用于验证趋势是否随 scale 保持或增强。
