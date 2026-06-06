# pythia-1b-error error-centric probing

- Total examples: 6600
- Correct model predictions: 655 (9.9%)
- Wrong model predictions: 5945 (90.1%)
- Interpretation tag: `wrong_hidden_states_align_more_with_model_predictions`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 12 | 0.512 |
| Model-pred probe on wrong samples | 15 | 0.952 |
| Correct-trained gold probe transfer to wrong | 11 | 0.074 |
| Correct-trained gold probe agrees with model wrong pred | 2 | 0.868 |
| Wrong-only gold-label probe | 9 | 0.497 |
| Wrong-only model-pred probe | 11 | 0.953 |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
