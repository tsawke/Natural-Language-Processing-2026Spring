# Qwen2.5-0.5B-error-smoke error-centric probing

- Total examples: 256
- Correct model predictions: 91 (35.5%)
- Wrong model predictions: 165 (64.5%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 20 | 0.237 |
| Model-pred probe on wrong samples | 22 | 0.717 |
| Correct-trained gold probe transfer to wrong | 19 | 0.156 |
| Correct-trained gold probe agrees with model wrong pred | 22 | 0.667 |
| Wrong-only gold-label probe | 13 | 0.317 |
| Wrong-only model-pred probe | 18 | 0.756 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
