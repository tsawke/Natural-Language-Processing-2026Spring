# 错误样本线性探测扩展分析报告

## 1. 为什么要做这个扩展

原始复现主要在模型预测正确的 in-domain 样本上做 linear probing。这个设置可以回答：

> 当模型已经给出正确 emotion 时，hidden states 中是否存在可线性解码的 emotion representation？

但它不能回答：

> 当模型答错时，错误来自哪里？hidden states 里是否还保留人工标注的正确 emotion，还是已经更接近模型自己的错误预测？

因此，本项目新增了 error-centric probing pipeline，对模型答错的样本也做线性探测，并分别使用两套标签：

- `gold label`：人工标注的 emotion
- `model predicted label`：模型实际输出的 emotion

## 2. 实验方法

对每个模型，在完整 enVent 数据上抽取每层 final-token hidden states，并记录模型在 emotion token 上的预测结果。然后划分 correct / wrong samples。

新增五组线性 probe：

| Probe family | 训练目标 | 用途 |
|---|---|---|
| `gold_all` | 所有样本的人工标签 | 测试 wrong samples 中是否还能读出人工正确 emotion |
| `model_pred_all` | 所有样本的模型预测标签 | 测试 wrong samples 中是否更容易读出模型自己的输出 |
| `correct_gold` | 只用 correct samples 的人工标签训练 | 测试“成功样本学到的 emotion 边界”能否迁移到 wrong samples |
| `wrong_gold` | 只用 wrong samples 的人工标签训练 | 测试 wrong samples 内部是否仍有 gold emotion 结构 |
| `wrong_model_pred` | 只用 wrong samples 的模型预测标签训练 | 测试 wrong samples 内部是否有模型错误决策结构 |

为了让实验更快、更适合多模型运行，错误分析默认使用 `RidgeClassifier` 作为线性分类器。它仍然是线性 probe，但比多层多 family 的 logistic regression 快很多。

## 3. 已完成模型

| Model | Correct / Total | Keep rate | Wrong -> Gold | Wrong -> Model Pred | Correct-trained -> Wrong Gold | Correct-trained -> Wrong Model |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B | 3415 / 6600 | 51.7% | 41.2% | 76.9% | 19.6% | 56.0% |
| OLMo-2-0425-1B | 2901 / 6600 | 44.0% | 48.1% | 79.0% | 18.0% | 59.5% |
| Qwen2.5-0.5B | 2332 / 6600 | 35.3% | 46.9% | 83.3% | 16.0% | 64.6% |

对应可视化：

- `Project/results/error_probe_aggregate_report.png`
- `Project/results/error_probe_aggregate_report.pdf`

## 4. 主要发现

### 4.1 错误样本不是随机失败

在三个模型上，wrong samples 的 hidden states 都可以较高准确率地线性解码出模型自己的预测标签：

- Qwen2.5-0.5B：83.3%
- OLMo-2-0425-1B：79.0%
- Qwen2.5-3B：76.9%

这说明模型答错时，内部表征并不是完全混乱的，而是形成了一个相对稳定、可线性读出的错误 emotion 决策方向。

### 4.2 人工标签在 wrong samples 中仍有信息，但明显弱于模型预测标签

wrong samples 上，人工 gold label 的可解码性只有约 41% 到 48%。相比之下，model predicted label 的可解码性达到约 77% 到 83%。

这表明错误样本中的 hidden states 更贴近模型自己的错误输出，而不是人工标签。换句话说，很多错误并不只是最后 LM head 偶然选错 token，而是中后层 representation 已经偏向了错误 emotion。

### 4.3 correct-trained probe 难以迁移到 wrong samples

只用 correct samples 训练出的 gold-label probe，在 wrong samples 上只能达到约 16% 到 20% 的 gold-label accuracy。

但同一个 probe 在 wrong samples 上反而经常更接近模型的错误预测，agreement 达到约 56% 到 65%。

这说明 correct samples 和 wrong samples 的 emotion representation 存在明显分布差异。成功样本中学到的线性 emotion 边界，不能很好泛化到失败样本。

### 4.4 模型变大后，错误率下降，但错误机制仍存在

Qwen2.5-3B 的 correct rate 比 Qwen2.5-0.5B 更高：

- Qwen2.5-0.5B：35.3%
- Qwen2.5-3B：51.7%

但是在答错的样本中，model predicted label 仍然比 gold label 更容易被 probe 解码。这说明 scale 提升减少了一部分错误，但剩余错误仍然具有类似的内部机制：hidden states 倾向于支持模型自己的错误 emotion。

## 5. 可以写进最终报告的结论

可以将这一部分作为项目的 extension / contribution：

> Beyond reproducing the original linear probing result on correctly predicted in-domain examples, we further perform error-centric probing on misclassified samples. We probe the same hidden states with both human gold labels and model-predicted labels. Across Qwen2.5-0.5B, OLMo-2-1B, and Qwen2.5-3B, wrong samples are consistently more linearly decodable as the model's own predictions than as the human labels. This suggests that many errors are not merely caused by a final-token readout accident; rather, the hidden representation itself often shifts toward an internally consistent but wrong emotion state.

中文解释可以写成：

> 原始复现说明模型在答对时，emotion representation 在中后层高度线性可分；我们的扩展进一步说明，模型答错时，hidden states 往往也不是随机的，而是更容易线性解码成模型自己的错误预测。也就是说，错误通常已经体现在内部表征中，而不只是最后输出层的偶然选择。

## 6. 当前局限

- 当前错误分析使用的是 final-token block output，仍然是通用 HuggingFace 近似 hook，不是官方代码中的全部 hook location。
- 默认分类器是 `RidgeClassifier`，与原始 logistic regression 不完全相同；如果需要严格一致，可以用 `--classifier logistic` 重新跑，但会慢很多。
- 当前只完成了 3 个代表模型的完整错误分析。后续可以继续跑 Qwen2.5-1.5B、Qwen3-4B、SmolLM2-1.7B、DeepSeek-R1-Distill-Qwen-1.5B。
- 这里只分析 emotion label 层面的错误来源，还可以继续加入 appraisal-level error probing，例如比较 wrong samples 中 pleasantness / unpleasantness / responsibility 等 appraisal 是否仍然可解码。

## 7. 相关文件

- Runner：`Project/run_error_probe_hf.py`
- Aggregate plotter：`Project/plot_error_probe_report.py`
- Aggregate report：`Project/results/error_probe_aggregate_report.md`
- Aggregate figure：`Project/results/error_probe_aggregate_report.png`
- Per-model outputs：
  - `Project/outputs_error_probe/Qwen2.5-0.5B-error`
  - `Project/outputs_error_probe/OLMo-2-0425-1B-error`
  - `Project/outputs_error_probe/Qwen2.5-3B-error`
