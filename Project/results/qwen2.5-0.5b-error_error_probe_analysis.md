# Qwen2.5-0.5B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 2332 (35.3%)
- Wrong model predictions: 4268 (64.7%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 15 | 0.469 |
| Model-pred probe on wrong samples | 23 | 0.833 |
| Correct-trained gold probe transfer to wrong | 17 | 0.160 |
| Correct-trained gold probe agrees with model wrong pred | 21 | 0.646 |
| Wrong-only gold-label probe | 16 | 0.520 |
| Wrong-only model-pred probe | 21 | 0.807 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
