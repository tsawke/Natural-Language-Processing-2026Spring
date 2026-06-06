# Error-centric probing aggregate report

## Summary

The extension probes wrong samples directly using two targets: human gold labels and the model's own predicted labels.
Across completed models, wrong-sample hidden states are more linearly decodable as the model's own predictions than as the human labels.
This supports an interpretation that many errors are already reflected in the internal representation/readout direction, not only in a final accidental token choice.

## Metrics

| Model | Correct | Keep | Wrong->Gold | Wrong->Model | Correct-trained->Wrong Gold | Correct-trained->Wrong Model | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-3B-error | 3415/6600 | 51.7% | L21 41.2% | L35 76.9% | 19.6% | 56.0% | `wrong_hidden_states_align_more_with_model_predictions` |
| Qwen3-4B-2507-error | 3415/6600 | 51.7% | L30 43.3% | L34 79.5% | 18.9% | 60.8% | `wrong_hidden_states_align_more_with_model_predictions` |
| Qwen2.5-1.5B-error | 3240/6600 | 49.1% | L21 42.9% | L27 80.7% | 19.6% | 59.3% | `wrong_hidden_states_align_more_with_model_predictions` |
| SmolLM2-1.7B-error | 3183/6600 | 48.2% | L21 40.7% | L23 73.3% | 15.4% | 58.0% | `wrong_hidden_states_align_more_with_model_predictions` |
| OLMo-2-0425-1B-error | 2901/6600 | 44.0% | L10 48.1% | L15 79.0% | 18.0% | 59.5% | `wrong_hidden_states_align_more_with_model_predictions` |
| Qwen2.5-0.5B-error | 2332/6600 | 35.3% | L15 46.9% | L23 83.3% | 16.0% | 64.6% | `wrong_hidden_states_align_more_with_model_predictions` |
| DeepSeek-R1-Distill-Qwen-1.5B-error | 2003/6600 | 30.3% | L26 42.8% | L27 66.9% | 15.5% | 36.6% | `wrong_hidden_states_align_more_with_model_predictions` |
| TinyLlama-1.1B-Chat-v1.0-error | 877/6600 | 13.3% | L19 56.8% | L18 90.4% | 8.1% | 80.0% | `wrong_hidden_states_align_more_with_model_predictions` |
| pythia-1b-error | 655/6600 | 9.9% | L12 51.2% | L15 95.2% | 7.4% | 86.8% | `wrong_hidden_states_align_more_with_model_predictions` |
| MiniCPM4-0.5B-error | 551/6600 | 8.3% | L5 42.6% | L0 99.9% | nan% | nan% | `wrong_hidden_states_align_more_with_model_predictions` |

## Interpretation for the project

- The original reproduction showed that correct/in-domain samples have highly decodable emotion representations.
- This extension shows that wrong samples are not simply random failures: their hidden states usually make the model's wrong label easier to decode than the human label.
- A correct-trained gold probe transfers poorly to wrong samples, while its outputs often agree with the model's wrong prediction. This suggests a distribution shift between successful and failed internal emotion states.
- For the final report, this can be framed as an error-source analysis: the model often forms an internally consistent but wrong emotion representation, especially around middle-to-late layers.

## Output files

- `Project/run_error_probe_hf.py`: per-model error-centric probing runner
- `Project/plot_error_probe_report.py`: aggregate report generator
- `Project/results/error_probe_aggregate_report.png`
- `Project/results/error_probe_aggregate_report.pdf`
