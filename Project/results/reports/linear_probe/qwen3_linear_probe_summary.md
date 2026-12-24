# Qwen3 Linear Probe Summary

Source repo: https://github.com/aminbana/emo-llm

Local source path: `Project/emo-llm`

Repo commit after clone: `efb4c842adbd171115dbb9a9f421646c89eb49c2`

Runner added: `Project/emo-llm/run_linear_probe_hf.py`

Report plotter added: `Project/plot_linear_probe_report.py`

Notes:
- Data: official `data/enVent_gen_Data.csv`, 6600 examples.
- Prompt: official default `joy_sadness_0`.
- Probe target: emotion label, linear logistic regression over each layer's final-token hidden state.
- Filter: in-domain filtering using the model's next-token logits over the 13 emotion labels.
- Causal interventions, activation patching, non-linear probing, and appraisal probing were not run.
- This runner uses standard Hugging Face hidden states, so it is architecture-agnostic for Qwen models. It does not reproduce the official hook-location split for attention/MLP residual locations.

| Model | Input examples | Filtered examples | Filter rate | Best test layer | Best test acc | Final layer test acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 6600 | 2122 | 32.15% | 25 | 0.9576 | 0.9529 |
| Qwen3-1.7B | 6600 | 2677 | 40.56% | 27 | 0.9086 | 0.9086 |

Result files copied here:
- `qwen3_0.6b_emotion_probe_line.pdf`
- `qwen3_0.6b_linear_probe_results.csv`
- `qwen3_0.6b_linear_probe_results.json`
- `qwen3_1.7b_emotion_probe_line.pdf`
- `qwen3_1.7b_linear_probe_results.csv`
- `qwen3_1.7b_linear_probe_results.json`
- `qwen3_linear_probe_report.pdf`
- `qwen3_linear_probe_report.png`

Reproduction commands:

```powershell
& 'python' run_linear_probe_hf.py --model_path ..\..\Labs\Lab7\Qwen3-0.6B --model_short_name Qwen3-0.6B --batch_size 8
& 'python' run_linear_probe_hf.py --model_path ..\..\Labs\Lab11\Qwen3-1.7B --model_short_name Qwen3-1.7B --batch_size 4
& 'python' ..\plot_linear_probe_report.py
```
