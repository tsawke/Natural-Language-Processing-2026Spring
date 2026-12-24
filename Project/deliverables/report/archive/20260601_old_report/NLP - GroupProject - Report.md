# Replicating and Extending Emotion Representation Probing in LLMs

**Target paper:** Tak et al. (2025), *Mechanistic Interpretability of Emotion Inference in Large Language Models*

**Members:** Member A, Member B, Member C

## 1. Objective and Research Questions

Tak et al. (2025) study how large language models infer emotions from textual situations and argue that emotion information becomes linearly decodable from hidden states after the model has produced the correct emotion label. Our project reproduces the paper's linear-probe component on smaller downloadable models and extends the analysis to the cases that the original filtering step removes: wrong model predictions.

We focus on two research questions. First, does the paper's filtered linear-probe conclusion still hold for smaller open models from different families? Second, when a model predicts the wrong emotion, do its hidden states still encode the human gold label, or do they align more strongly with the model's own mistaken label?

## 2. Target Paper and Dataset

The target paper uses the crowd-enVENT dataset, a collection of English emotional vignettes. Each example describes an everyday event and is annotated with a self-reported emotion label from $13$ options, such as joy, sadness, guilt, shame, fear, disgust, anger, and neutral. The dataset also contains appraisal variables, but our reproduction mainly uses the event text and emotion labels.

The relevant pipeline is: prompt a causal language model to predict an emotion label, keep examples where the model agrees with the human label, extract hidden states, and train layer-wise linear classifiers to decode the emotion.

## 3. Method

**Filtered linear probe.** For each model, we first run emotion prediction on the enVENT examples. We retain only examples for which the model prediction matches the human gold label. For each retained example, we extract hidden states layer by layer and train linear classifiers to predict the emotion label. We report both the model's original filter accuracy and the best probe accuracy across layers.

**Error-sample probe.** The filtered setup cannot explain failures because all wrong predictions are removed. We therefore probe wrong samples using two targets:

| Target | Interpretation |
|:-:|:-:|
| $y_{\mathrm{wrong}}\to y_{\mathrm{gold}}$ | Decode the human gold emotion from wrong-sample hidden states. |
| $y_{\mathrm{wrong}}\to y_{\mathrm{model}}$ | Decode the model's own mistaken prediction from wrong-sample hidden states. |

If $y_{\mathrm{wrong}}\to y_{\mathrm{model}}$ is higher, the hidden state is aligned with a structured but wrong decision.

## 4. Experimental Setup

We evaluated Qwen2.5, Qwen3, OLMo, Pythia, TinyLlama, SmolLM2, DeepSeek, InternLM, and MiniCPM variants. Most model runs and all completed error-probe experiments were executed locally. Selected linear-probe runs were also executed on the server cluster; these runs added the full-data `OLMo-1B-hf` result and provided an independent Qwen2.5 consistency check. The final table uses one deduplicated row per model.

## 5. Filtered Linear-Probe Results

The primary result contains $13$ model rows: $12$ local full-data runs and $1$ additional server-cluster `OLMo-1B-hf` run.

![Linear-probe results across evaluated models](../figures/merged_linear_probe_summary.png)

| Model | Env. | Filtered | Filter Acc. | Best Probe | Error Probe |
|:-:|:-:|:--:|:--:|:--:|:-:|
| `internlm2_5-1_8b-chat` | local | $599$ | $9.1\%$ | $97.5\%$ | no |
| `TinyLlama-1.1B` | local | $877$ | $13.3\%$ | $97.2\%$ | yes |
| `pythia-1b` | local | $654$ | $9.9\%$ | $96.2\%$ | yes |
| `OLMo-2-0425-1B-Instruct` | local | $2901$ | $44.0\%$ | $96.0\%$ | yes |
| `Qwen3-0.6B` | local | $2122$ | $32.2\%$ | $95.8\%$ | no |
| `Qwen3-4B-Instruct-2507` | local | $3415$ | $51.7\%$ | $95.6\%$ | yes |
| `Qwen2.5-0.5B-Instruct` | local | $2332$ | $35.3\%$ | $95.5\%$ | yes |
| `Qwen2.5-1.5B-Instruct` | local | $3240$ | $49.1\%$ | $95.4\%$ | yes |
| `SmolLM2-1.7B-Instruct` | local | $3183$ | $48.2\%$ | $94.8\%$ | yes |
| `Qwen2.5-3B-Instruct` | local | $3415$ | $51.7\%$ | $94.7\%$ | yes |
| `Qwen3-1.7B` | local | $2677$ | $40.6\%$ | $90.9\%$ | no |
| `OLMo-1B-hf` | server | $1355$ | $20.5\%$ | $90.8\%$ | no |
| `DeepSeek-R1-Distill-Qwen-1.5B` | local | $2002$ | $30.3\%$ | $90.8\%$ | yes |

The reproduction supports the paper's main representation-level conclusion. Once examples are filtered to correct model predictions, emotion labels are highly linearly decodable from hidden states across many model families. Most best probe accuracies exceed $90\%$, and several exceed $95\%$. The local and server Qwen2.5 runs are close: $35.3\%$ versus $35.5\%$ filter accuracy and $95.5\%$ versus $95.1\%$ best probe accuracy.

## 6. Error-Sample Extension

The extension covers $10$ completed error-probe runs. The key comparison is between decoding the human gold label and decoding the model's own wrong label from hidden states on misclassified examples.

![Error-sample probing](../figures/merged_error_probe_alignment.png)

| Model | Keep Acc. | $y_{\mathrm{wrong}}\to y_{\mathrm{gold}}$ | $y_{\mathrm{wrong}}\to y_{\mathrm{model}}$ |
|:-:|:--:|:--:|:--:|
| `Qwen2.5-3B` | $51.7\%$ | $41.2\%$ | $76.9\%$ |
| `Qwen3-4B-2507` | $51.7\%$ | $43.3\%$ | $79.5\%$ |
| `Qwen2.5-1.5B` | $49.1\%$ | $42.9\%$ | $80.7\%$ |
| `SmolLM2-1.7B` | $48.2\%$ | $40.7\%$ | $73.3\%$ |
| `OLMo-2-0425-1B` | $44.0\%$ | $48.1\%$ | $79.0\%$ |
| `Qwen2.5-0.5B` | $35.3\%$ | $46.9\%$ | $83.3\%$ |
| `DeepSeek-Qwen-1.5B` | $30.3\%$ | $42.8\%$ | $66.9\%$ |
| `TinyLlama-1.1B` | $13.3\%$ | $56.8\%$ | $90.4\%$ |
| `pythia-1b` | $9.9\%$ | $51.2\%$ | $95.2\%$ |
| `MiniCPM4-0.5B` | $8.3\%$ | $42.6\%$ | $99.9\%$ |

Across all completed runs, the model-prediction target is more decodable than the gold target. This suggests that many wrong answers are not caused by the absence of emotion information in the representation. Instead, the hidden state often contains a coherent internal decision that points toward the wrong emotion category.

## 7. Discussion and Conclusion

The filtered linear-probe results and the error-probe results together clarify what high probe accuracy does and does not mean. A high filtered-probe score means that, conditional on the model already predicting the correct emotion, its hidden state carries a linearly accessible emotion representation. It does not imply that the model will reliably choose the correct emotion before filtering.

Our project reproduces the linear-probe finding of Tak et al. (2025) on a wider set of smaller downloadable models and extends the analysis to wrong predictions. Correct emotion predictions usually have clean linearly decodable hidden-state structure, supporting the target paper's main claim. However, wrong predictions often have an even stronger linear signal for the model's own wrong label. The main lesson is therefore not simply that emotion is linearly decodable, but that linear decodability must be interpreted together with whether the model's decision is correct.

Future work should reproduce the causal intervention pipeline on a smaller subset of models, complete more server-side error probing for models that were unstable locally, and test whether the same pattern appears in Chinese emotion-inference data.

## Reference

Ala N. Tak, Amin Banayeeanzade, Anahita Bolourani, Mina Kian, Robin Jia, and Jonathan Gratch. 2025. *Mechanistic Interpretability of Emotion Inference in Large Language Models*. Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.679/
