# Lab11 Prompt Notebook 补全说明

## 1. Notebook 概览

这份 notebook 主要围绕“大语言模型的本地运行”和“few-shot prompting”展开。

前半部分 T1 是说明性质的内容，介绍如何安装 `llama.cpp`、下载模型并在本地运行模型。后半部分 T2 是主要的代码实践：使用 MMLU 多选题数据集，构造 prompt，并调用本地 Hugging Face causal language model 做单题推理。

在 T2 中，notebook 的流程大致如下：

1. 导入 `transformers`、`torch`、`json`、`numpy` 等依赖。
2. 定义 prompt 构造工具函数：
   - `format_subject()`：把 `high_school_mathematics` 这样的 subject 名转换成自然语言短语。
   - `format_example()`：把一道多选题格式化成题目、A/B/C/D 四个选项和 `Answer:`。
   - `format_shots()`：把 few-shot 示例格式化成带答案的示例 prompt。
   - `gen_prompt()`：把任务说明、few-shot 示例和当前待回答问题拼成完整输入。
3. 加载 Qwen2.5 和 Qwen3 模型。
4. 读取 `MMLU_ID_test.json` 和 `MMLU_ID_prompt.json`：
   - `MMLU_ID_test.json` 存放测试题。
   - `MMLU_ID_prompt.json` 存放每个 subject 对应的 few-shot 示例。
5. 选取 `high_school_mathematics` 这个 subject，构造 few-shot prompt。
6. 调用 `inference()` 让模型预测答案，并输出模型选择的选项和置信度。
7. 最后再用 zero-shot prompt 测试模型在没有 few-shot 示例时的表现。

## 2. 我补全了哪些部分

本次只补全了 `lab11_prompt.ipynb` 中 `inference()` 函数里的 TODO 区域，没有修改 `original_files` 目录中的原始文件。

具体补全了三段逻辑：

1. 对完整输入 `full_input` 进行 tokenizer 编码，并把输入张量移动到模型所在设备。
2. 让模型只生成 1 个新 token，同时取出这一步生成时的 logits。
3. 从 logits 中抽取 `A/B/C/D` 四个候选答案对应的分数，做 softmax 得到四个选项的概率。

## 3. 补全部分的详细解释

### 3.1 Tokenizer 编码

补全代码先调用：

```python
model.eval()
device = model.device if hasattr(model, "device") else next(model.parameters()).device
inputs = tokenizer(full_input, return_tensors="pt").to(device)
```

这里做了三件事：

1. `model.eval()` 把模型切换到推理模式。这样 dropout 等训练时才需要的随机行为会被关闭，输出更稳定。
2. `device` 找到模型当前所在设备，比如 CPU 或 GPU。
3. `tokenizer(full_input, return_tensors="pt")` 把字符串 prompt 转换成 PyTorch tensor，例如 `input_ids` 和 `attention_mask`。

因为模型和输入必须在同一个设备上计算，所以最后用 `.to(device)` 把 tokenizer 产生的输入也移动到模型所在设备。

### 3.2 生成一个 token 并取 logits

多选题的答案只需要输出一个选项字母，因此代码使用：

```python
gen_kwargs = {
    "max_new_tokens": 1,
    "do_sample": False,
    "return_dict_in_generate": True,
    "output_scores": True,
}
```

这些参数的含义是：

- `max_new_tokens=1`：只让模型继续生成一个 token。
- `do_sample=False`：不用随机采样，而是使用确定性的生成方式，方便复现实验。
- `return_dict_in_generate=True`：让 `generate()` 返回结构化结果。
- `output_scores=True`：要求模型返回每一步生成时的分数，也就是 logits。

随后根据 tokenizer 是否有 `pad_token_id` 或 `eos_token_id` 设置 `pad_token_id`，避免生成时因为 padding token 缺失而出现额外警告：

```python
if tokenizer.pad_token_id is not None:
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
elif tokenizer.eos_token_id is not None:
    gen_kwargs["pad_token_id"] = tokenizer.eos_token_id
```

真正推理时使用：

```python
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
logits = outputs.scores[0][0]
```

`torch.no_grad()` 表示不计算梯度，可以节省显存和计算开销。`outputs.scores[0]` 是第 1 个新 token 的词表分数，形状大致是 `[batch_size, vocab_size]`。因为 notebook 一次只推理一道题，所以 `[0]` 取出 batch 中唯一一个样本，得到形状为 `[vocab_size]` 的 logits。

直观地说，`logits` 就是模型在当前位置对整个词表里每个 token 的“原始打分”。分数越高，模型越倾向于把这个 token 作为下一个输出。

### 3.3 计算 A/B/C/D 的概率

MMLU 是四选一任务，所以不需要关心整个词表里所有 token 的概率，只需要看 `A`、`B`、`C`、`D` 四个 token：

```python
choice_token_ids = [
    tokenizer.encode(choice, add_special_tokens=False)[0] for choice in choices
]
choice_logits = logits[choice_token_ids]
probs = torch.softmax(choice_logits, dim=0).detach().cpu().numpy()
```

这段代码的逻辑是：

1. `tokenizer.encode(choice, add_special_tokens=False)` 把 `"A"`、`"B"`、`"C"`、`"D"` 分别转成 token id。
2. `logits[choice_token_ids]` 从完整词表 logits 中，只取出四个选项对应的分数。
3. `torch.softmax(choice_logits, dim=0)` 把四个原始分数转换成归一化概率。

例如，如果模型对四个选项的 logits 分别是：

```text
A: 0.0
B: 3.0
C: 1.0
D: 2.0
```

softmax 后 `B` 的概率最高，因此函数会返回答案 `"B"`，同时把这个最大概率作为 `confidence`。

最后，原 notebook 里已有的代码会执行：

```python
output_text = {0: "A", 1: "B", 2: "C", 3: "D"}[np.argmax(probs)]
confidence = np.max(probs)
```

也就是选择概率最大的选项作为模型答案，并返回该选项的置信度。

## 4. 运行注意

这份 notebook 的完整运行依赖两个模型路径：

- `qwen2.5-7b-instruct`
- `Qwen3-1.7B`

运行时需要确保这两个模型目录或 Hugging Face 模型标识在当前环境中可访问。数据文件则位于 `Labs/Lab11/MMLU`，本次补全没有修改这些数据文件，也没有修改 `Labs/Lab11/original_files`。

我使用 `nlp` conda 环境对补全后的 `inference()` 做了轻量验证：通过一个 dummy tokenizer 和 dummy model 检查了 prompt 拼接、单 token logits 读取、A/B/C/D softmax 概率计算和答案选择流程，验证结果能够正确选择 logits 最高的选项。
