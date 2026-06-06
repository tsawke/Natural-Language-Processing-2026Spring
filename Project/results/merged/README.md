# Merged Canonical Results

This directory is the single merged result set for the project.
It combines local Windows experiments with selected server-cluster experiments.

Merge policy:

- Local full-data linear-probe runs are primary when a local full result exists.
- Server `qwen2.5` is used as an independent consistency check for local `Qwen2.5-0.5B-Instruct`, not duplicated.
- Server `OLMo-1B-hf` is included as a primary server-cluster full-data run.
- Server diagnostic subsets with 48 or 200 examples are retained in raw downloads but excluded from primary claims.
- Error-probe results come from local completed full runs.

## Primary Merged Linear-Probe Results

| Model | Environment | Filtered N | Filter Acc. | Best Probe | Best Layer | Error Probe |
|---|---|---:|---:|---:|---:|---|
| internlm2_5-1_8b-chat | local Windows | 599 | 9.1% | 97.5% | 18 | no |
| TinyLlama-1.1B-Chat-v1.0 | local Windows | 877 | 13.3% | 97.2% | 20 | yes |
| pythia-1b | local Windows | 654 | 9.9% | 96.2% | 15 | yes |
| OLMo-2-0425-1B-Instruct | local Windows | 2901 | 44.0% | 96.0% | 15 | yes |
| Qwen3-0.6B | local Windows | 2122 | 32.2% | 95.8% | 25 | no |
| Qwen3-4B-Instruct-2507 | local Windows | 3415 | 51.7% | 95.6% | 35 | yes |
| Qwen2.5-0.5B-Instruct | local Windows | 2332 | 35.3% | 95.5% | 21 | yes |
| Qwen2.5-1.5B-Instruct | local Windows | 3240 | 49.1% | 95.4% | 26 | yes |
| SmolLM2-1.7B-Instruct | local Windows | 3183 | 48.2% | 94.8% | 19 | yes |
| Qwen2.5-3B-Instruct | local Windows | 3415 | 51.7% | 94.7% | 33 | yes |
| Qwen3-1.7B | local Windows | 2677 | 40.6% | 90.9% | 27 | no |
| OLMo-1B-hf | server cluster | 1355 | 20.5% | 90.8% | 14 / loc 7 | no |
| DeepSeek-R1-Distill-Qwen-1.5B | local Windows | 2002 | 30.3% | 90.8% | 24 | yes |

## Error-Probe Summary

| Model | Keep Acc. | Wrong -> Gold | Wrong -> Model Prediction | Verdict |
|---|---:|---:|---:|---|
| Qwen2.5-3B-error | 51.7% | 41.2% | 76.9% | wrong_hidden_states_align_more_with_model_predictions |
| Qwen3-4B-2507-error | 51.7% | 43.3% | 79.5% | wrong_hidden_states_align_more_with_model_predictions |
| Qwen2.5-1.5B-error | 49.1% | 42.9% | 80.7% | wrong_hidden_states_align_more_with_model_predictions |
| SmolLM2-1.7B-error | 48.2% | 40.7% | 73.3% | wrong_hidden_states_align_more_with_model_predictions |
| OLMo-2-0425-1B-error | 44.0% | 48.1% | 79.0% | wrong_hidden_states_align_more_with_model_predictions |
| Qwen2.5-0.5B-error | 35.3% | 46.9% | 83.3% | wrong_hidden_states_align_more_with_model_predictions |
| DeepSeek-R1-Distill-Qwen-1.5B-error | 30.3% | 42.8% | 66.9% | wrong_hidden_states_align_more_with_model_predictions |
| TinyLlama-1.1B-Chat-v1.0-error | 13.3% | 56.8% | 90.4% | wrong_hidden_states_align_more_with_model_predictions |
| pythia-1b-error | 9.9% | 51.2% | 95.2% | wrong_hidden_states_align_more_with_model_predictions |
| MiniCPM4-0.5B-error | 8.3% | 42.6% | 99.9% | wrong_hidden_states_align_more_with_model_predictions |

## Raw Server Bundles

Raw server downloads remain under `Project/server_downloads/` for traceability.
The final report and slides live under `Project/deliverables/` and use only the merged canonical files in this directory.