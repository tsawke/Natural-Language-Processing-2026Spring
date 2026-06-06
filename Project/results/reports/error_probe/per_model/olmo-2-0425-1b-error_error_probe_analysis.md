# OLMo-2-0425-1B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 2901 (44.0%)
- Wrong model predictions: 3699 (56.0%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 10 | 0.481 |
| Model-pred probe on wrong samples | 15 | 0.790 |
| Correct-trained gold probe transfer to wrong | 9 | 0.180 |
| Correct-trained gold probe agrees with model wrong pred | 12 | 0.595 |
| Wrong-only gold-label probe | 8 | 0.501 |
| Wrong-only model-pred probe | 11 | 0.726 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
