# internlm2_5-1_8b-chat-error-smoke2 error-centric probing

- Total examples: 16
- Correct model predictions: 2 (12.5%)
- Wrong model predictions: 14 (87.5%)
- Interpretation tag: `mixed_or_insufficient`

## Key metrics

| Metric | Layer | Value |
|---|---:|---:|
| Gold-label probe on wrong samples | 0 | 0.200 |
| Model-pred probe on wrong samples | - | - |
| Correct-trained gold probe transfer to wrong | - | - |
| Correct-trained gold probe agrees with model wrong pred | - | - |
| Wrong-only gold-label probe | 0 | 0.250 |
| Wrong-only model-pred probe | - | - |

## How to read this

If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.
