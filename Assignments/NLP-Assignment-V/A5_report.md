# CS310 - NLP - Assignment V - Report

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.05.27

## DPO for GPT-2 355M Human Alignment

This report summarizes the Direct Preference Optimization (DPO) implementation and evaluation for the provided GPT-2 355M SFT model on the preference dataset.

## Experimental Setup

| Item | Setting |
| --- | --- |
| Preference dataset | `instruction-data-with-preference.json` |
| Number of preference pairs | 1100 |
| Split | 85% train, 10% test, 5% validation |
| Train / test / validation size | 935 / 110 / 55 |
| Initial policy model | `gpt2-355M-sft-instruction-mask1.pth` |
| Frozen reference model for DPO | `gpt2-355M-sft-instruction-mask1.pth` |
| AlpacaEval reference outputs | `reference_outputs.json` (old baseline accepted by instructor) |
| Model config | GPT-2 355M (`emb_dim=1024`, `n_layers=24`, `n_heads=16`) |
| Batch size | 2 |
| Gradient accumulation | 4 |
| Effective batch size | 8 |
| Learning rate | `5e-6` |
| Weight decay | `0.01` |
| DPO beta | `0.1` |
| Epochs | 1 |
| Mixed precision | AMP fp16 |

## Requirement 1: DPO Code

The completed script is `run_dpo.py`. It implements the required components:

- `PreferenceDataset`, using the assignment prompt template with `chosen` and `rejected` responses.
- `custom_collate_fn`, including prompt masking so the DPO loss is applied only to response tokens.
- `init_data_loaders`, with deterministic 85/10/5 train/test/validation splits.
- `compute_dpo_loss`, `compute_logprobs`, and `compute_dpo_loss_batch`.
- `train_model_dpo_simple`, with a train-mode policy model and eval-mode frozen reference model.

The training loop tracks DPO loss, chosen reward, rejected reward, reward margin, tokens seen, and optimizer steps.

## Requirement 2: Training Results

The DPO model checkpoint is saved to:

```text
a5_outputs/dpo/gpt2-medium355M-dpo.pth
```

The detailed training metrics are saved in:

```text
a5_outputs/dpo/training_summary.json
```

Training curves:

![DPO training and validation loss](a5_outputs/dpo/dpo_loss_curve.png)

![DPO reward margin](a5_outputs/dpo/dpo_reward_margin_curve.png)

Training summary:

| Metric | Value |
| --- | --- |
| Final training loss | `0.5559` |
| Final validation loss | `0.6314` |
| Final training reward margin | `3.8587` |
| Final validation reward margin | `1.3008` |
| Training time | `2.10` minutes |

## Requirement 3: AlpacaEval Generation and Evaluation

The DPO model responses are generated with:

```bash
python generate_dpo_responses.py \
  --input original_files/alpaca_eval.json \
  --output a5_outputs/eval/model_outputs.json \
  --model a5_outputs/dpo/gpt2-medium355M-dpo.pth \
  --generator_name gpt2-medium355M-dpo
```

The output file follows the AlpacaEval format and contains `dataset`, `instruction`, `output`, and `generator` fields.

Evaluation command:

```bash
OPENAI_CLIENT_CONFIG_PATH="D:/workspace/Natural-Language-Processing-2026Spring/Assignments/NLP-Assignment-V/openai_configs.yaml" \
alpaca_eval evaluate \
  --model_outputs "D:/workspace/Natural-Language-Processing-2026Spring/Assignments/NLP-Assignment-V/a5_outputs/eval/model_outputs.json" \
  --reference_outputs "D:/workspace/Natural-Language-Processing-2026Spring/Assignments/NLP-Assignment-V/original_files/reference_outputs.json" \
  --annotators_config "D:/workspace/Natural-Language-Processing-2026Spring/Assignments/NLP-Assignment-V/qwen_judge"
```

Evaluation results:

| Metric | Value |
| --- | --- |
| Win rate against old baseline | `74.99%` |
| Length-controlled win rate | `77.87%` |
| Discrete win rate | `75.22%` |
| Number of evaluated examples | `805` |
| Leaderboard file | `a5_outputs/eval/leaderboard.csv` |
| Annotation file | `a5_outputs/eval/annotations.json` |
| Real terminal rerun log | `a5_outputs/eval_real_terminal/terminal_output.txt` |

Terminal evaluation result:

The screenshot below was captured from the real terminal run of the AlpacaEval/Qwen evaluation. The rerun used the same `model_outputs.json`, old accepted `reference_outputs.json` baseline, and `qwen_judge` annotator configuration. The printed leaderboard reports `74.99%` win rate and `77.87%` length-controlled win rate over 805 examples.

[Terminal screenshot retained locally]
