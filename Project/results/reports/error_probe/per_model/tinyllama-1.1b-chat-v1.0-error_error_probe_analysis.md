# TinyLlama-1.1B-Chat-v1.0-error error-centric probing

- Total examples: 6600
- Correct model predictions: 877 (13.3%)
- Wrong model predictions: 5723 (86.7%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 19 | 0.568 |
| Model-pred probe on wrong samples | 18 | 0.904 |
| Correct-trained gold probe transfer to wrong | 18 | 0.081 |
| Correct-trained gold probe agrees with model wrong pred | 17 | 0.800 |
| Wrong-only gold-label probe | 15 | 0.613 |
| Wrong-only model-pred probe | 19 | 0.908 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
