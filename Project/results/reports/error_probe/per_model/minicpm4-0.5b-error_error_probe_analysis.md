# MiniCPM4-0.5B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 551 (8.3%)
- Wrong model predictions: 6049 (91.7%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 5 | 0.426 |
| Model-pred probe on wrong samples | 0 | 0.999 |
| Correct-trained gold probe transfer to wrong | - | - |
| Correct-trained gold probe agrees with model wrong pred | - | - |
| Wrong-only gold-label probe | 5 | 0.437 |
| Wrong-only model-pred probe | 0 | 0.999 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
