# NLP Group Project Presentation Script, Chinese

目标时长：约 4 分 55 秒。References 页不主动讲，除非老师提问。

## 三人分工

- Member A：Slides 1-2，开场、背景和项目目标，预计 1.5 分钟。
- Member B：Slides 3-4，linear probing 方法和错误样本扩展，预计 1.5 分钟。
- Member C：Slides 5-9，主要结果和总结，预计 2 分钟。

## Member A, Slides 1-2, 预计 1.5 分钟

大家好，我们是 Member A、Member B 和 Member C。我们的项目研究 small language models 中的情绪表征。简单来说，我们不只是想看模型能不能预测对情绪，还想看情绪信息是在模型内部哪些层逐渐出现的。

我们的起点是 Tak et al. 的 ACL Findings 论文。它在 crowd-enVENT 数据集上研究 emotion inference，并发现情绪相关表征在中间层最明显。我们主要复现其中的 linear probing 部分，并把它放到更多小型可下载模型上测试。然后我们增加了一个问题：当模型答错时，它的 hidden state 里面更接近人工标签，还是已经更支持模型自己的错误答案？

所以这次汇报的主线其实很简单：正确样本会不会向 human-aligned 的情绪表征收敛，而错误样本会不会向 model-biased 的错误标签分叉。接下来 Member B 会先介绍我们怎么用 probes 来测试这个问题。

## Member B, Slides 3-4, 预计 1.5 分钟

我们用的方法是 linear probing。这里的 enVENT text 指的是 crowd-enVENT 数据集里的短事件文本，比如描述一个让人开心、害怕或难过的生活场景。Probe 可以理解成一个简单的线性分类器，训练在模型每一层的 hidden state 上。流程是：先让模型从 13 个情绪标签中选一个；如果预测和人工标注一致，就保留样本；再提取每一层的 last-token hidden state，并分别训练 probe。Probe 准确率越高，说明这一层越容易读出情绪信息。

这里最关键的是 filter。原论文只看模型答对的样本，这样噪声更少，但失败样本也被过滤掉了。我们的 error-sample probe 专门看答错样本，比较 gold label，也就是人工正确标签；以及 model's mistaken label，也就是模型错选的标签。这样可以判断 hidden state 更接近正确答案，还是更支持模型自己的错误答案。

有了这个设置之后，下面 Member C 来讲结果。

## Member C, Slides 5-9, 预计 2 分钟

第一个结果先提醒我们一件事：filtered probe accuracy 高，不代表模型本身直接预测情绪也强。我们测试了 Qwen、OLMo、Pythia、TinyLlama、SmolLM2、DeepSeek、InternLM 和 MiniCPM 等模型，很多模型的 best filtered probe accuracy 都超过 90%。但一些模型在 filtering 前的直接准确率仍然很低。也就是说，它们答对的那部分样本很容易被 probe 解码，但模型在进入 filter 前经常已经做错了。

对于正确样本，结果和原论文比较一致。Layer-wise curves 会在 mid-to-upper layers 上升并逐渐饱和，说明 human-aligned 的有效情绪表征主要在这些层变得清楚。右边的 confusion matrices 也说明小模型的错误不是均匀随机的，比如 TinyLlama 容易偏向 trust，Pythia 容易偏向 anger，InternLM 容易偏向 joy。

错误样本的模式就不一样了。Wrong samples 并不会向 human gold label 收敛，反而会越来越对齐模型自己的 mistaken label。比如 Qwen2.5-0.5B 对 model label 的 probe accuracy 是 83.3%，但对 gold label 只有 46.9%。这说明很多错误不是单纯缺少情绪信息，而是模型内部已经形成了一个比较明确的错误状态。

Transfer-probe check 也支持这个结论。我们把在正确样本上训练的 probes 应用到错误样本上。如果 wrong hidden states 仍然保留了 human label，那么 gold transfer 应该会比较强。但结果是 gold alignment 很弱，wrong examples 更对齐模型自己的 mistaken label，尤其是在上层。

最后的 takeaway 是一个 dual-curve contrast：正确样本在 mid-to-upper layers 收敛，而错误样本向 model-biased labels 分叉。这一方面支持原论文的 linear-probe 发现，另一方面也说明 correct-only filter 会隐藏一个重要失败模式。对于 small LLMs，linear decodability 必须和 pre-filter accuracy 以及 error behavior 一起解释。谢谢大家。
