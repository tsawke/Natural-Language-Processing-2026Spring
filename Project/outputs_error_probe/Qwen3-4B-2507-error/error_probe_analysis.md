# Qwen3-4B-2507-error error-centric probing

- Total examples: 6600
- Correct model predictions: 3415 (51.7%)
- Wrong model predictions: 3185 (48.3%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 30 | 0.433 |
| Model-pred probe on wrong samples | 34 | 0.795 |
| Correct-trained gold probe transfer to wrong | 19 | 0.189 |
| Correct-trained gold probe agrees with model wrong pred | 35 | 0.608 |
| Wrong-only gold-label probe | 15 | 0.413 |
| Wrong-only model-pred probe | 35 | 0.644 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
