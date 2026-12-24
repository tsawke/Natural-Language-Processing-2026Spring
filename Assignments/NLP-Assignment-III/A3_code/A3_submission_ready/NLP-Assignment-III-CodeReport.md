# NLP - Assignment III - Code Report

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.04.18

## Experimental Setup

### Data source

The assignment uses the provided `wiki_zh_2019.zip` Chinese Wikipedia dump. I implemented a dedicated extraction script `extract_wikizh.py` that reads the zip file directly, parses every JSONL shard line by line, and writes extracted `.txt` shards under `data/wiki_zh_extracted/` while preserving the original shard structure (`AA` to `AM`).

For each JSON record, I concatenate:

```text
title + "\n\n" + text + "\n<|endoftext|>\n"
```

This keeps article structure while inserting an explicit document boundary token for tokenizer training and GPT pretraining.

### Tokenizer setup

The tokenizer is trained from scratch with the following configuration:

- tokenizer type: BPE
- pre-tokenizer: `ByteLevel`
- vocabulary size: `52000`
- minimum frequency: `2`
- special token: `<|endoftext|>`
- training backend: `files`

The tokenizer script supports both full-corpus file-backend training and a representative-sample mode. On the local 32 GB RAM laptop, the final submitted tokenizer was trained from a representative sample built from all `1274` extracted shards:

- sample bytes per shard target: `128 KB`
- sample size actually written: `153.88 MB`
- sampled documents: `143,847`

After tokenizer training, I counted tokens on the **full extracted corpus**, giving the final full-corpus token count used in this report.

### Pretraining setup

I kept the required GPT architecture unchanged except for `vocab_size`, which must match the tokenizer:

- `context_length = 1024`
- `emb_dim = 768`
- `n_heads = 12`
- `n_layers = 12`
- `drop_rate = 0.1`
- `qkv_bias = False`
- `vocab_size = 52000`

The completed `run_pretrain.py` supports:

- local tokenizer JSON loading
- directory-based shard streaming
- file-level `90/10` train/validation split
- periodic evaluation and checkpointing
- `global_step` and `tokens_seen` tracking
- interrupt-safe checkpoint save
- final `model_final.pth`
- `training_summary.json`
- automatic loss plotting
- resuming from a saved checkpoint

The final local training run used:

- learning rate: `1e-4`
- batch size: `2`
- train ratio: `0.9`
- eval frequency: `500`
- eval batches: `5`
- checkpoint frequency: `5000`
- minimum epochs: `1`
- `full_epochs_only = True`
- `num_workers = 0` for safe Windows execution

### Hardware and environment

The final run was completed locally in the `conda` environment `nlp` with CUDA-enabled PyTorch:

- PyTorch: `2.10.0+cu128`
- device: `NVIDIA GeForce RTX 5070 Ti Laptop GPU`
- total GPU memory: `11.94 GB`
- peak allocated GPU memory during training: `9.18 GB`

## Requirement 1: Data Extraction and Preprocessing

The extraction pipeline is implemented in `extract_wikizh.py`. It:

- opens `wiki_zh_2019.zip` directly
- iterates through all shard files in the zip
- parses each line as JSON
- reads `title` and `text`
- writes extracted `.txt` shards grouped by original subfolder
- records summary statistics in `a3_outputs/extraction_summary.json`

Final extraction statistics:

- processed shard files: `1274`
- extracted documents: `1,043,224`
- written characters: `469,185,476`
- skipped lines: `0`
- malformed JSON lines: `0`

Shard folder counts:

- `AA` to `AL`: `100` files each
- `AM`: `74` files

This matches the expected extracted shard structure.

## Requirement 2: Tokenizer Training and Comparison

The tokenizer pipeline is implemented in `train_tokenizer_from_scratch.py`. It supports:

- single-file or recursive directory input
- `ByteLevel` and `Whitespace` pre-tokenizers
- low-memory file-backend training
- optional representative-sample training on large corpora
- heartbeat logging
- full-corpus token counting after training
- statistics export to `tokenizer_stats.json`

Final tokenizer artifacts:

- tokenizer JSON: `a3_outputs/wikizh_tokenizer_bytelevel_52000.json`
- statistics JSON: `a3_outputs/tokenizer_stats.json`
- full-corpus token count: `269,978,452`
- final vocab size: `52,000`

The comparison script `compare_tokenizers.py` is implemented as a CLI and supports:

- `--tokenizer`
- `--text`
- local HuggingFace GPT-2 tokenizer if cached
- offline `tiktoken gpt2` fallback when local HuggingFace GPT-2 is unavailable

Qualitative comparison on three Chinese samples:

```text
Text: 太阳照常升起。
Trained tokenizer: ['太阳', '照', '常', '升起', '。']
GPT-2: 16 tokens, mostly partial-byte Chinese fragments

Text: 今天天气很好，我们去图书馆学习自然语言处理。
Trained tokenizer: ['今天', '天气', '很好', '，', '我们', '去', '图书馆', '学习', '自然', '语言', '处理', '。']
GPT-2: 45 tokens, heavily fragmented

Text: 大语言模型需要合适的分词器才能更好地处理中文。
Trained tokenizer: ['大', '语言', '模型', '需要', '合适', '的分', '词', '器', '才能', '更好地', '处理', '中文', '。']
GPT-2: 48 tokens, heavily fragmented
```

The trained tokenizer clearly produces more natural Chinese token pieces than GPT-2, which is an English byte-level tokenizer and therefore splits Chinese much more aggressively.

## Requirement 3: Pretraining Script Completion and Final Hyperparameters

The completed `run_pretrain.py` uses shard-streaming data loading from `data/wiki_zh_extracted/` so the full corpus does not need to be read into RAM at once. Train and validation splits are done at the file level with a `90/10` split.

Final model configuration:

- `vocab_size = 52000`
- `context_length = 1024`
- `emb_dim = 768`
- `n_heads = 12`
- `n_layers = 12`
- `drop_rate = 0.1`
- `qkv_bias = False`

Final training hyperparameters:

- learning rate: `1e-4`
- batch size: `2`
- train ratio: `0.9`
- eval frequency: `500`
- eval batches: `5`
- checkpoint frequency: `5000`
- minimum epochs: `1`
- `full_epochs_only = True`
- target tokens setting: `100,000,000`

Additional implementation details:

- the script requires CUDA by default and only falls back to CPU if `--allow_cpu` is explicitly passed
- the final successful run resumed from `checkpoint_step_020000.pt`
- the final output directory is `a3_outputs/pretrain_full_bs2`

Because `vocab_size` is larger than the original GPT-2 small vocabulary, the total parameter count is also larger than the usual 124M reference. The final run used the required 12-layer GPT-small-style architecture, and the resulting total parameter count was `165,686,784`.

## Requirement 4: Training Results

Final training results from `a3_outputs/pretrain_full_bs2/training_summary.json`:

- completed epochs: `1`
- global step: `118,495`
- tokens seen: `242,677,760`
- final train loss: `4.9339`
- final validation loss: `4.3947`
- final validation perplexity: `81.02`
- data split: `1146` train files and `128` validation files

These results satisfy the latest clarified grading target:

- `tokens_seen` is well above the empirical `100M` token reference
- the final validation loss is below `5.0`
- the run already satisfies the relaxed “1 epoch with val_loss < 5.0” expectation

`242,677,760` seen tokens is about `2.43x` the `100M` empirical reference, so the final run comfortably exceeds the expected training scale.

Loss curve:

![](a3_outputs/pretrain_full_bs2/loss.png)

Final submitted training artifacts:

- `a3_outputs/pretrain_full_bs2/model_final.pth`
- `a3_outputs/pretrain_full_bs2/training_summary.json`
- `a3_outputs/pretrain_full_bs2/loss.pdf`

## Conclusion

This assignment now includes the full requested pipeline:

- Chinese Wikipedia extraction and preprocessing
- tokenizer training from scratch
- tokenizer comparison against GPT-2
- shard-streaming GPT pretraining on CUDA
- checkpointing, resume support, summary logging, and loss plotting

The final local run completed one full epoch on the training split, saw `242.68M` tokens, and achieved **train loss `4.9339` / validation loss `4.3947`**, which meets the latest clarified performance target for the assignment.
