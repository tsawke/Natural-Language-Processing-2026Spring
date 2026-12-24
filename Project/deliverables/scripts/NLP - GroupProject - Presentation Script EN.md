# NLP Group Project Presentation Script, English

Target speaking time: about 4 minutes 55 seconds. References are skipped unless asked.

## Speaker Split

- Member A: Slides 1-2, opening, background, and project goal, about 1.5 minutes.
- Member B: Slides 3-4, probing method and the error-sample extension, about 1.5 minutes.
- Member C: Slides 5-9, main results and conclusion, about 2 minutes.

## Member A, Slides 1-2, about 1.5 minutes

Good morning. We are Member A, Member B, and Member C. Our project is about emotion representation probing in small language models. In simple terms, we want to know not only whether a model predicts an emotion correctly, but also where that emotion information appears inside the model.

The starting point is Tak et al.'s ACL Findings paper. They study emotion inference on crowd-enVENT and show that emotion-related representations become especially clear in the middle layers. We focus on the linear-probing part of their pipeline and reproduce it on smaller downloadable models. Then we add one extra question: what happens when the model is wrong? Does its hidden state still contain the human label, or does it already support the model's own mistaken label?

So the whole talk follows one contrast: correct examples converge toward human-aligned emotion representations, while wrong examples may diverge toward model-biased labels. Member B will first explain how we test that with probes.

## Member B, Slides 3-4, about 1.5 minutes

The method is linear probing. Here, enVENT text means a short event vignette from crowd-enVENT, such as a life situation that may imply joy, fear, or sadness. A probe is a simple linear classifier trained on each layer's hidden state. The flow is: ask the model to choose one of 13 emotion labels, keep examples where its answer matches the human annotation, extract last-token hidden states, and train one probe per layer. Higher probe accuracy means emotion information is easier to read from that layer.

The key limitation is the filter. The original setup only studies correct examples, which reduces noise but removes failures. Our error-sample probe looks at wrong examples and compares two targets: the gold label, meaning the human annotation, and the model's mistaken label. This tells us whether the hidden state is closer to the correct answer or to the model's own wrong answer.

With that setup, Member C will walk through the results.

## Member C, Slides 5-9, about 2 minutes

The first result is a useful warning: high filtered probe accuracy does not mean high direct emotion accuracy. Across Qwen, OLMo, Pythia, TinyLlama, SmolLM2, DeepSeek, InternLM, and MiniCPM, the best filtered probe accuracy is usually above 90 percent. But some models still have low pre-filter accuracy. So their correct examples are easy to decode, even though the model often fails before filtering.

For the correct subset, the pattern is close to the target paper. The layer-wise curves rise and saturate around mid-to-upper layers. That suggests valid, human-aligned emotion representations consolidate there. The confusion matrices also show that small models fail unevenly before filtering. For example, TinyLlama tends toward trust, Pythia toward anger, and InternLM toward joy.

The wrong subset looks different. Wrong examples do not converge toward the human gold label. Instead, they increasingly align with the model's own mistaken label. For example, Qwen2.5-0.5B reaches 83.3 percent for the model label, but only 46.9 percent for the gold label. This suggests many errors are not just missing emotion information; they are committed wrong states.

The transfer-probe check supports the same story. Probes trained on correct samples transfer weakly to gold labels on wrong samples. If wrong hidden states still carried the human label, we would expect stronger gold transfer. Instead, wrong examples align more with the model's mistaken label, especially in upper layers.

The takeaway is the dual-curve contrast. Correct samples converge at mid-to-upper layers, while wrong samples diverge toward model-biased labels. This supports the original linear-probe finding, but also shows why the correct-only filter hides an important failure mode. For small LLMs, we should interpret linear decodability together with pre-filter accuracy and error behavior. Thank you.
