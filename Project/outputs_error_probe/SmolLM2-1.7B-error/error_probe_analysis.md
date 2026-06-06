# SmolLM2-1.7B-error error-centric probing

- Total examples: 6600
- Correct model predictions: 3183 (48.2%)
- Wrong model predictions: 3417 (51.8%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 21 | 0.407 |
| Model-pred probe on wrong samples | 23 | 0.733 |
| Correct-trained gold probe transfer to wrong | 23 | 0.154 |
| Correct-trained gold probe agrees with model wrong pred | 23 | 0.580 |
| Wrong-only gold-label probe | 23 | 0.399 |
| Wrong-only model-pred probe | 23 | 0.663 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
