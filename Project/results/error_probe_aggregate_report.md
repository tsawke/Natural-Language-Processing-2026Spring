# Error-centric probing aggregate report

## Summary

The extension probes wrong samples directly using two targets: human gold labels and the model's own predicted labels.
Across completed models, wrong-sample hidden states are more linearly decodable as the model's own predictions than as the human labels.
This supports an interpretation that many errors are already reflected in the internal representation/readout direction, not only in a final accidental token choice.

## Metrics

| Model | Correct | Keep | Wrong->Gold | Wrong->Model | Correct-trained->Wrong Gold | Correct-trained->Wrong Model | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2.5-3B-error | 3415/6600 | 51.7% | L21 41.2% | L35 76.9% | 19.6% | 56.0% | `wrong_hidden_states_align_more_with_model_predictions` |
| OLMo-2-0425-1B-error | 2901/6600 | 44.0% | L10 48.1% | L15 79.0% | 18.0% | 59.5% | `wrong_hidden_states_align_more_with_model_predictions` |
| Qwen2.5-0.5B-error | 2332/6600 | 35.3% | L15 46.9% | L23 83.3% | 16.0% | 64.6% | `wrong_hidden_states_align_more_with_model_predictions` |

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
