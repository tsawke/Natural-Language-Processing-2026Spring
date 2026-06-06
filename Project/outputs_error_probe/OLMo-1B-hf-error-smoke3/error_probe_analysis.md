# OLMo-1B-hf-error-smoke3 error-centric probing

- Total examples: 64
- Correct model predictions: 3 (4.7%)
- Wrong model predictions: 61 (95.3%)
- Interpretation tag: `mixed_or_insufficient`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 1 | 0.133 |
| Model-pred probe on wrong samples | - | - |
| Correct-trained gold probe transfer to wrong | - | - |
| Correct-trained gold probe agrees with model wrong pred | - | - |
| Wrong-only gold-label probe | 5 | 0.133 |
| Wrong-only model-pred probe | - | - |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
