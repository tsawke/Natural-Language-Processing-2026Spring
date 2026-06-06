# Qwen2.5-3B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 3415 (51.7%)
- Wrong model predictions: 3185 (48.3%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 21 | 0.412 |
| Model-pred probe on wrong samples | 35 | 0.769 |
| Correct-trained gold probe transfer to wrong | 22 | 0.196 |
| Correct-trained gold probe agrees with model wrong pred | 35 | 0.560 |
| Wrong-only gold-label probe | 19 | 0.407 |
| Wrong-only model-pred probe | 26 | 0.642 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
