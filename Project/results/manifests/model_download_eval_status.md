# Optional model download and linear-probe status

Generated on 2026-05-22.

## Download status

All optional model directories were downloaded under `Project/models`.

For large Chinese/Qwen-family models, ModelScope was used when Hugging Face downloads were slow. For remaining Hugging Face-only models, `download_model_weights_direct.py` was used with resume support. The duplicate `Project/OLMo-1B-hf.zip` archive was removed after confirming the extracted copy exists at `Project/models/OLMo-1B-hf`.

## Linear probe status

`all_models_linear_probe_report.pdf/png` includes the models with trainable strict in-domain probes, plus the previous Qwen3-0.6B and Qwen3-1.7B runs.

| Model | Strict in-domain probe status | Kept | Classes | Best test acc | Final-layer acc | Note |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek-R1-Distill-Qwen-1.5B | completed with rare-class fallback | 2002/6600 | 12 | 90.8% | 89.0% | dropped `disgust` because only 1 filtered example |
| OLMo-2-0425-1B-Instruct | completed | 2901/6600 | 13 | 96.0% | 96.0% | broad class coverage |
| Qwen2.5-0.5B-Instruct | completed | 2332/6600 | 13 | 95.5% | 95.1% | broad class coverage |
| Qwen2.5-1.5B-Instruct | completed | 3240/6600 | 13 | 95.4% | 94.9% | broad class coverage |
| Qwen2.5-3B-Instruct | completed | 3415/6600 | 13 | 94.7% | 94.4% | broad class coverage |
| Qwen3-4B-Instruct-2507 | completed | 3415/6600 | 13 | 95.6% | 95.6% | broad class coverage |
| SmolLM2-1.7B-Instruct | completed | 3183/6600 | 13 | 94.8% | 94.2% | broad class coverage |
| TinyLlama-1.1B-Chat-v1.0 | completed, but narrow filtered subset | 877/6600 | 6 | 97.2% | 96.6% | high accuracy is less comparable because most emotions were filtered out |
| internlm2_5-1_8b-chat | completed, but narrow filtered subset | 599/6600 | 4 | 97.5% | 96.7% | high accuracy is less comparable because most emotions were filtered out |
| pythia-1b | completed with rare-class fallback, narrow filtered subset | 654/6600 | 8 | 96.2% | 96.2% | dropped `guilt`; filtered set is dominated by `anger` |
| OLMo-1B-hf | not trainable under strict in-domain filter | 550/6600 | 1 | n/a | n/a | all retained examples were `anger` |
| MiniCPM4-0.5B | not trainable under strict in-domain filter | 551/6600 | 2 raw, 1 usable | n/a | n/a | 550 `neutral`, 1 `boredom`; stratified probe is not meaningful |

## Interpretation note

The broad-coverage models still show the paper-like pattern: linear probe accuracy rises strongly with depth and reaches high final-layer accuracy. Very small or weakly aligned models can also show high probe accuracy after filtering, but only because the in-domain filter collapses to a few emotions; those runs should be reported as filter-collapse cases rather than direct evidence of broad emotion encoding.
