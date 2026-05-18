# Lab10 DPO Notebook 补全说明

## 1. Notebook 概览

这份 notebook 讲的是 Direct Preference Optimization, DPO 的核心数据准备和 loss 计算流程。它使用 `instruction-data-with-preference.json`，其中每条数据都包含：

- `instruction` 和 `input`：给模型看的任务输入。
- `chosen`：偏好数据中更好的回答。
- `rejected`：偏好数据中较差的回答。
- `output`：原始参考输出，本实验主要使用 `chosen` 和 `rejected`。

整体流程可以分成两部分：

1. T1 准备偏好数据：
   把同一个 prompt 下的 `chosen` 和 `rejected` 分别拼成完整文本，tokenize 后送入 `PreferenceDataset`，再通过 `custom_collate_fn` padding 成 batch，并生成 mask。

2. T2 定义 DPO loss：
   分别用 policy model 和 reference model 计算 chosen/rejected 序列的 token-level loss，再根据 DPO 公式鼓励 policy model 更偏向 chosen，远离 rejected。

notebook 后半部分会加载同一个 `gpt2-355M-sft.pth` 到 policy model 和 reference model 中，并用前面构造好的 batch 测试 DPO loss。

## 2. 我补全了哪些部分

本次只补全了 `lab10_dpo.ipynb` 中 TODO 区域，没有修改 `original_files`。

补全内容包括：

1. `PreferenceDataset` 中 prompt、chosen、rejected 的格式化和 tokenization。
2. `custom_collate_fn` 中 chosen/rejected 序列的 padding、mask 构造和最大长度截断。
3. `compute_dpo_loss` 中 DPO log-ratio 和 loss 的计算。
4. `compute_logprobs` 中 shifted token prediction 的 cross-entropy 计算。
5. `compute_dpo_loss_batch` 中 policy/reference 两个模型的 batch loss 串联。

## 3. 关键补全逻辑详解

### 3.1 PreferenceDataset

`PreferenceDataset` 的作用是把原始 JSON 数据提前转换成 token id，避免每个 batch 训练时反复 tokenize。

补全后的核心逻辑是：

```python
prompt = format_input(entry)
chosen = format_response(entry['chosen'])
rejected = format_response(entry['rejected'])

prompt_tokens = tokenizer.encode(prompt)
chosen_full_tokens = tokenizer.encode(chosen_full_text)
rejected_full_tokens = tokenizer.encode(rejected_full_text)
```

其中 `prompt` 是 instruction 和 input 组成的模型输入；`chosen` 和 `rejected` 都会带上 `### Response:` 这一段回答前缀。随后 notebook 原本的代码会把它们拼成：

```python
chosen_full_text = prompt + '\n\n' + chosen
rejected_full_text = prompt + '\n\n' + rejected
```

这样一个样本里会同时保存三份 token：

- `prompt`：只包含问题部分。
- `chosen`：问题加偏好回答。
- `rejected`：问题加非偏好回答。

后面 mask prompt 时会用到 `prompt` 的长度。

### 3.2 custom_collate_fn

一个 batch 中不同回答长度通常不同，所以要 padding 到同一长度。补全代码是：

```python
padded = sequence + [pad_token_id] * (max_length_common - len(sequence))
```

这里 `max_length_common` 是当前 batch 内 chosen 和 rejected 的共同最大长度，并额外加了 1 个 padding 位置。这样 chosen 和 rejected 可以堆叠成整齐的 tensor。

然后构造 mask：

```python
mask = torch.tensor(padded) != pad_token_id
if allowed_max_length is not None:
    padded = padded[:allowed_max_length]
    mask = mask[:allowed_max_length]
```

mask 中：

- 非 padding token 是 `True`。
- padding token 是 `False`。
- 如果设置 `allowed_max_length=1024`，序列和 mask 都会被截断到模型上下文长度内。

接着 notebook 原有代码会执行：

```python
if mask_prompt_tokens:
    mask[:prompt.shape[0]+2] = False
```

这一步会把 prompt 部分也设成 `False`，让 DPO loss 主要关注回答部分，而不是问题部分。直观地说，我们不是训练模型“更喜欢某个问题”，而是训练模型在同一个问题下“更喜欢 chosen 回答”。

### 3.3 compute_logprobs

这个函数名字叫 `compute_logprobs`，但按照 notebook 自带测试，它实际计算的是 shifted token prediction 的 cross-entropy，也就是正的 negative log likelihood, NLL。

补全后的逻辑是：

```python
logits = logits[:, :-1, :]
targets = targets[:, 1:]
log_probs = F.cross_entropy(
    logits.permute(0, 2, 1), targets, reduction="none"
)
```

语言模型在位置 `t-1` 的输出用来预测位置 `t` 的 token，所以：

- `logits[:, :-1, :]` 去掉最后一个位置，因为最后一个位置没有下一个 token 可预测。
- `targets[:, 1:]` 去掉第一个 token，因为第一个 token 没有前文预测它。
- `permute(0, 2, 1)` 是因为 PyTorch 的 `F.cross_entropy` 需要类别维度在第 2 维，即 `[batch, vocab, seq]`。

如果传入 `selection_mask`，函数只会在 mask 为 `True` 的 token 上求平均。这样 padding 和 prompt 都不会影响回答部分的 DPO 分数。

### 3.4 compute_dpo_loss

DPO 的核心思想是比较 policy model 和 reference model 在 chosen/rejected 上的相对偏好。

由于本 notebook 的 `compute_logprobs()` 返回的是 NLL，数值越小表示模型越喜欢这个序列。因此补全时使用：

```python
model_logratios = model_rejected_logprobs - model_chosen_logprobs
ref_logratios = ref_rejected_logprobs - ref_chosen_logprobs
```

如果 chosen 的 NLL 比 rejected 更小，那么 `rejected_nll - chosen_nll` 就会是正数，表示模型更偏好 chosen。然后计算：

```python
logits = beta * (model_logratios - ref_logratios)
loss = -F.logsigmoid(logits).mean()
```

其中 `beta` 控制 policy model 相对 reference model 偏离的强度。`F.logsigmoid` 对应 DPO 公式里的 `log sigma`。当 policy model 比 reference model 更偏向 chosen 时，`logits` 变大，loss 会变小。

### 3.5 compute_dpo_loss_batch

这个函数把前面几块拼起来：

```python
policy_chosen_log_probas = compute_logprobs(
    policy_model(batch["chosen"]), batch["chosen"], batch["chosen_mask"]
)
policy_rejected_log_probas = compute_logprobs(
    policy_model(batch["rejected"]), batch["rejected"], batch["rejected_mask"]
)
```

先把 batch 中的 chosen/rejected 和 mask 移到 policy model 所在设备，再用 policy model 分别计算 chosen 和 rejected 的 masked NLL。这样即使前面的 collate 已经把 batch 放到 GPU，而模型仍在 CPU，也不会出现设备不一致的报错。

reference model 也做同样的事，但放在 `torch.no_grad()` 中：

```python
with torch.no_grad():
    ref_chosen_log_probas = compute_logprobs(...)
    ref_rejected_log_probas = compute_logprobs(...)
```

reference model 只是一个固定基准，不需要反向传播更新参数，所以这里关闭梯度能节省显存和计算。reference 侧算出的 NLL 会移动回 policy model 所在设备，再和 policy 的 NLL 一起计算 DPO loss。

最后调用：

```python
loss, chosen_rewards, rejected_rewards = compute_dpo_loss(...)
```

返回的 `loss` 用于训练 policy model；`chosen_rewards` 和 `rejected_rewards` 是用于观察训练趋势的辅助量。

## 4. 验证情况

我使用 `nlp` conda 环境做了轻量验证：

- notebook JSON 可以正常解析。
- 用本地 `Labs/Lab8/gpt2-mini` tokenizer 代替 `tiktoken` 做数据和 collate 测试，前两个样本得到 notebook 期望的 batch 形状：`chosen` 和 `rejected` 都是 `(2, 82)`。
- `compute_logprobs()` 与 notebook 自带的 `F.cross_entropy` 测试一致，结果为 `1.8617`。
- 用 dummy policy/reference model 跑通了 `compute_dpo_loss_batch()`，能返回有限 loss 和形状正确的 reward 向量。

沙箱环境中 `tiktoken.get_encoding("gpt2")` 会尝试联网下载 GPT-2 BPE 缓存，但网络被限制，因此我没有完整执行 notebook 中依赖 tiktoken 的原始测试 cell。补全代码本身仍然按 notebook 的 tiktoken 接口 `tokenizer.encode(...)` 编写。
