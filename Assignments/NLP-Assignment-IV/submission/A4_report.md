# CS310 NLP Assignment 4 Report

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.05.06

## SFT for GPT-2 355M

This report summarizes the supervised fine-tuning (SFT) experiments for a GPT-2 model with 355M parameters on the provided instruction-following dataset.

## Experimental Setup

| Item | Setting |
| --- | --- |
| Dataset | `instruction-data.json` |
| Pretrained model | `gpt2-355M.pth` |
| Model config | GPT-2 355M (`emb_dim=1024`, `n_layers=24`, `n_heads=16`) |
| Split | 85% train, 10% test, 5% validation |
| Train / test / validation size | 935 / 110 / 55 |
| Batch size | 8 |
| Learning rate | `5e-5` |
| Weight decay | `0.1` |
| Decoding | Greedy decoding |
| Judge model | `gpt-oss:20b` via local Ollama |

The generated response JSON files contain 110 test entries. Each entry has the required keys:

- `instruction`
- `input`
- `output`
- `model_response`

## Requirement 1: SFT Training Script

The completed training script is `run_sft.py`. It loads the pretrained GPT-2 355M weights by instantiating `GPTModel` and calling:

```python
model.load_state_dict(torch.load(args.model_path, map_location=device))
```

The script implements the required components:

- `format_input`
- `InstructionDataset`
- `custom_collate_fn`
- `init_data_loaders`
- `train_model`
- `generate`

## Requirement 2: Mask Instruction and Input Tokens

The masking condition is controlled by:

```bash
--mask_instructions 1
```

The implementation includes:

- `InstructionDatasetMask`
- `self.instruction_lengths`
- `custom_collate_fn_mask`
- `ignore_index = -100` for instruction/input target positions

The masking run is the best-performing run and is used as the successful SFT run in this report.

## Training and Validation Loss Curves

The following plot shows the training and validation losses for the masking condition.

![Training and validation loss curves for masking](a4_outputs/mask/loss_mask.png)

Masking training summary:

| Metric | Value |
| --- | --- |
| `mask_instructions` | `1` |
| Epochs | `5` |
| Train losses | `[0.7958, 0.3371, 0.1663, 0.1020, 0.0628]` |
| Validation losses | `[0.6652, 0.6598, 0.7876, 0.7648, 0.7859]` |
| Final saved model | `a4_outputs/mask/sft_model_mask.pth` |
| Responses | `a4_outputs/mask/responses_mask.json` |

## Requirement 3: LLM-as-a-Judge Evaluation

The responses were evaluated using `ollama_evaluate_v2.py` with a local Ollama server:

```bash
python ollama_evaluate_v2.py --file_path responses.json --url 127.0.0.1 --port 11434
```

The evaluation uses deterministic judge settings (`seed=123`, `temperature=0`).

## Non-Masking Condition

Command:

```bash
python ollama_evaluate_v2.py --file_path a4_outputs/nonmask/responses_nonmask.json --url 127.0.0.1 --port 11434
```

Judge output:

```text
Ollama running locally: True
Number of scores: 110 of 110
Average score: 2.40
```

Terminal output image:

[Terminal screenshot retained locally]

## Masking Condition

Command:

```bash
python ollama_evaluate_v2.py --file_path a4_outputs/mask/responses_mask.json --url 127.0.0.1 --port 11434
```

Judge output:

```text
Ollama running locally: True
Number of scores: 110 of 110
Average score: 2.52
```

Terminal output image:

[Terminal screenshot retained locally]

## Results

| Condition | Test samples | Average judge score |
| --- | ---: | ---: |
| Non-masking | 110 | 2.40 |
| Masking instruction/input tokens | 110 | 2.52 |

The masking condition achieves the expected score above 2.5 and performs better than the non-masking baseline. This is consistent with the purpose of masking instruction/input tokens: the model is optimized more directly on the response part rather than spending loss budget on reproducing the prompt.

## Submitted Files

The submission package includes:

- `run_sft.py`
- `responses.json`
- `A4_report.pdf`
- `a4_outputs/mask/responses_mask.json`
- `a4_outputs/nonmask/responses_nonmask.json`
- loss plots, judge outputs, and training summaries for both conditions
- `utils.py`
- `ollama_evaluate_v2.py`
- `caddy-cert.pem`
