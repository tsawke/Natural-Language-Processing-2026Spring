# DeepSeek-R1-Distill-Qwen-1.5B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 2003 (30.3%)
- Wrong model predictions: 4597 (69.7%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 26 | 0.428 |
| Model-pred probe on wrong samples | 27 | 0.669 |
| Correct-trained gold probe transfer to wrong | 1 | 0.155 |
| Correct-trained gold probe agrees with model wrong pred | 27 | 0.366 |
| Wrong-only gold-label probe | 26 | 0.389 |
| Wrong-only model-pred probe | 26 | 0.654 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
