# Emotion Representation Probing in Small LLMs: Replication and Error-Sample Extension of Tak et al. (ACL Findings 2025)

**Members:** Member A, Member B, Member C  
**Course:** CS310 Natural Language Processing  
**Target paper:** Tak et al. (2025), *Mechanistic Interpretability of Emotion Inference in Large Language Models*

## Abstract

Large language models (LLMs) achieve promising results in emotion prediction, yet small models underperform on the same task. This project reproduces and extends the linear-probe component of Tak et al. (2025), asking where emotion information becomes linearly decodable inside smaller downloadable LLMs. The filtered probe reproduces the paper's successful-inference setting: after filtering to correct predictions, emotion labels are usually highly decodable and layer-wise curves converge in mid-to-upper layers. Our extension probes the examples removed by this filter. On wrong predictions, hidden states do not converge toward the human gold label; instead, they increasingly align with the model's own mistaken label. The main finding is therefore a dual-curve contrast: correct samples converge toward human-aligned emotion representations, while wrong samples diverge toward model-biased erroneous labels.

## 1. Introduction

Large language models (LLMs) achieve promising results in emotion prediction, yet small models underperform on the same task. Emotion inference requires a model to connect textual events with affective and social interpretations.

Tak et al. (2025) study emotion inference on crowd-enVENT via linear probing and activation patching; strongest signals appear in middle layers. Their motivation is to explore the mechanisms through which these models process emotional stimuli. Our project focuses on the linear-probe part of their pipeline because it is the most directly reproducible component under course-project compute constraints.

We study two research questions. First, does the filtered linear-probe result remain visible in smaller open models that can be downloaded and evaluated under course-project constraints, and do their failures happen before filtering or across all layers? Second, when a model predicts the wrong emotion, do hidden states still encode the human gold label, or do they align more with the model's own mistaken label? We frame the project around a dual-curve contrast: correctly predicted samples should converge toward human-aligned emotion representations, while misclassified samples may diverge toward model-biased labels.

## 2. Background and Dataset

The target paper uses the crowd-enVENT dataset, a collection of English emotional vignettes. Each "enVENT text" is a short event description, such as a situation that implies joy, fear, or sadness. Each example is annotated with a self-reported emotion label from $13$ classes, including joy, pride, surprise, trust, relief, neutral, boredom, sadness, fear, guilt, shame, disgust, and anger. The dataset also includes appraisal variables, but our reproduction mainly uses the event text and emotion label.

The target paper's probing workflow is a two-stage procedure: infer emotion labels via LLM prompting, keeping correct predictions, and then identify mid-layer emotion representations with linear probes. The full paper also validates key regions with causal interventions. In our reproduction, hidden states from the retained examples are used as features for linear probes. This filtered setup studies representations conditional on successful prediction, but it does not explain model failure cases. Our extension directly targets this gap by comparing the correct subset and wrong subset as two layer-wise trajectories.

## 3. Method

The probing design follows two roles: the filtered probe reproduces the paper; the wrong-sample probe tests what the filter hides. For each input vignette, the model predicts an emotion label. We then probe whether emotion labels are linearly decodable from layer-wise hidden states after in-domain prediction. Let $y_i$ denote the human gold label and $\hat{y}_i$ denote the model prediction. The filtered probing set is:

$$
\mathcal{D}_{\mathrm{keep}} = \{i : \hat{y}_i = y_i\}.
$$

For each retained example and layer $\ell$, we extract the last-token hidden state $h_i^{(\ell)}$ and train a linear classifier:

$$
p(y \mid h_i^{(\ell)}) = \mathrm{softmax}(W_\ell h_i^{(\ell)} + b_\ell).
$$

For wrong predictions, we compare decodability of the human gold label vs. the model's mistaken label.

| Component | Main purpose | Output |
|:-:|:-:|:-:|
| Emotion prediction | measure direct model task accuracy | filter accuracy |
| Filtered probe | train linear classifiers on correctly predicted examples, following the paper | best probe accuracy |
| Wrong-gold probe | test human-label signal on failures | $y_{\mathrm{wrong}}\to y_{\mathrm{gold}}$ |
| Wrong-model probe | test model-decision signal on failures | $y_{\mathrm{wrong}}\to y_{\mathrm{model}}$ |

We evaluated Qwen2.5, Qwen3, OLMo, Pythia, TinyLlama, SmolLM2, DeepSeek, InternLM, and MiniCPM variants. For each model family, we report one canonical result row and use the same filtered-probe and error-probe definitions.

## 4. Filtered Probes and Correct-Subset Convergence

![Filtered linear-probe results across evaluated models](../figures/merged_linear_probe_summary.png)

High filtered probe accuracy can coexist with low pre-filter accuracy. The bars show the best linear-probe accuracy across layers, and the orange points show the model's original emotion prediction accuracy before filtering. This distinction matters because a model can have easily decodable correct examples while still failing on many examples before filtering.

| Model | Filtered | Filter Acc. | Best Probe | Best Layer | Error Probe |
|:-:|:--:|:--:|:--:|:--:|:-:|
| `InternLM2.5-1.8B` | $599$ | $9.1\%$ | $97.5\%$ | $18$ | no |
| `TinyLlama-1.1B` | $877$ | $13.3\%$ | $97.2\%$ | $20$ | yes |
| `Pythia-1B` | $654$ | $9.9\%$ | $96.2\%$ | $15$ | yes |
| `OLMo-2-1B` | $2901$ | $44.0\%$ | $96.0\%$ | $15$ | yes |
| `Qwen3-0.6B` | $2122$ | $32.2\%$ | $95.8\%$ | $25$ | no |
| `Qwen3-4B` | $3415$ | $51.7\%$ | $95.6\%$ | $35$ | yes |
| `Qwen2.5-0.5B` | $2332$ | $35.3\%$ | $95.5\%$ | $21$ | yes |
| `Qwen2.5-1.5B` | $3240$ | $49.1\%$ | $95.4\%$ | $26$ | yes |
| `SmolLM2-1.7B` | $3183$ | $48.2\%$ | $94.8\%$ | $19$ | yes |
| `Qwen2.5-3B` | $3415$ | $51.7\%$ | $94.7\%$ | $33$ | yes |
| `Qwen3-1.7B` | $2677$ | $40.6\%$ | $90.9\%$ | $27$ | no |
| `OLMo-1B-hf` | $1355$ | $20.5\%$ | $90.8\%$ | $14$ | no |
| `DeepSeek-Qwen-1.5B` | $2002$ | $30.3\%$ | $90.8\%$ | $24$ | yes |

The reproduction supports the paper's representation-level claim. Once examples are filtered to correct model predictions, emotion labels are highly linearly decodable from hidden states across many model families. Model coverage includes Qwen, OLMo, Pythia, TinyLlama, SmolLM2, DeepSeek, InternLM, and MiniCPM. Best filtered probe accuracy is usually above $90\%$, with several models above $95\%$. For example, `OLMo-1B-hf` reaches $90.8\%$ best probe accuracy, and multiple Qwen variants remain around the mid-$90\%$ range.

The result also separates two abilities. Some models have low filter accuracy but high filtered-probe accuracy, so high probe accuracy $\neq$ high direct emotion accuracy. The main weakness for these models is often pre-filter emotion prediction, not uniform absence of layer-wise emotion signal. For correctly predicted samples, layer-wise curves converge at mid-to-upper layers. The best layers are typically middle-to-late layers: for example, Qwen2.5-0.5B peaks at layer $21$, Qwen2.5-3B at layer $33$, Qwen3-4B at layer $35$, and OLMo-2-0425-1B peaks at layer $15$ with $96.0\%$ best probe accuracy.

![Layer-wise probes for 12 models](../figures/linear_probe_reproduction_dashboard.png)

This figure is the current-case analogue of the target paper's probe heatmap for hidden states. It supports the same broad pattern: filtered emotion probes rise and saturate around mid-to-upper layers. We do not claim a complete reproduction of the paper's MHSA/FFN panels because our current pipeline stores hidden-state probes only.

![All linear-probe confusion matrices](../figures/linear_probe_confusion_matrices_all.png)

Pre-filter confusions are model-specific: Qwen is near-diagonal, while TinyLlama tends toward trust, Pythia toward anger, and InternLM toward joy.

## 5. Wrong-Sample Divergence

![Error-sample probing](../figures/merged_error_probe_alignment.png)

On wrong samples, hidden states align more with the model's mistaken prediction than the human label. This is the divergence side of the story: wrong examples do not show the same human-label convergence observed on correct examples.

![Aggregate error-probe report](../figures/error_probe_aggregate_report.png)

The aggregate report combines the wrong-label versus gold-label probe comparison, model confidence on correct and wrong examples, wrong-sample decodability across relative depth, and transfer of correct-trained probes to wrong samples. It shows the same divergence pattern across multiple views of the completed error-probe models.

| Model | Keep Acc. | $y_{\mathrm{wrong}}\to y_{\mathrm{gold}}$ | Layer | $y_{\mathrm{wrong}}\to y_{\mathrm{model}}$ | Layer |
|:-:|:--:|:--:|:--:|:--:|:--:|
| `Qwen2.5-3B` | $51.7\%$ | $41.2\%$ | $21$ | $76.9\%$ | $35$ |
| `Qwen3-4B` | $51.7\%$ | $43.3\%$ | $30$ | $79.5\%$ | $34$ |
| `Qwen2.5-1.5B` | $49.1\%$ | $42.9\%$ | $21$ | $80.7\%$ | $27$ |
| `SmolLM2-1.7B` | $48.2\%$ | $40.7\%$ | $21$ | $73.3\%$ | $23$ |
| `OLMo-2-1B` | $44.0\%$ | $48.1\%$ | $10$ | $79.0\%$ | $15$ |
| `Qwen2.5-0.5B` | $35.3\%$ | $46.9\%$ | $15$ | $83.3\%$ | $23$ |
| `DeepSeek-Qwen-1.5B` | $30.3\%$ | $42.8\%$ | $26$ | $66.9\%$ | $27$ |
| `TinyLlama-1.1B` | $13.3\%$ | $56.8\%$ | $19$ | $90.4\%$ | $18$ |
| `Pythia-1B` | $9.9\%$ | $51.2\%$ | $12$ | $95.2\%$ | $15$ |
| `MiniCPM4-0.5B` | $8.3\%$ | $42.6\%$ | $5$ | $99.9\%$ | $0$ |

![Probe-transfer proxy heatmaps](../figures/paper_style_current_case_transfer_proxy_heatmaps.png)

This figure is not an activation-patching result. It is a probe-transfer proxy: a probe trained on correct examples is evaluated on wrong examples to test whether the transferred signal aligns with the human gold label or with the model's mistaken label. Weak gold-label transfer and stronger model-label alignment confirm the correct/wrong bifurcation pattern.

![Illustrative per-layer error-probe report for Qwen2.5-0.5B](../figures/error_probe_report_qwen25_05b.png)

Across all completed error-probe runs, the model-prediction target is more decodable than the gold target. Gold-label decodability stays relatively flat or oscillating, while model-label decodability often rises in upper layers. The aggregate report shows this behavior not only in the bar comparison, but also in the relative-depth curves and the correct-trained probe transfer curves. The per-layer `error_probe_report` files also show where this signal appears. For Qwen2.5-0.5B, the wrong-sample gold-label probe peaks at layer $15$, while the wrong-sample model-label probe peaks later at layer $23$ and reaches much higher accuracy. Similar later-layer shifts appear for Qwen2.5-3B, Qwen2.5-1.5B, OLMo-2-1B, and Pythia-1B.

Interpretation: many mistakes are internally committed wrong decisions, not simply absent emotion information or last-layer noise. Correct inputs converge toward human-aligned labels, while wrong inputs fork toward the model's label.

## 6. Discussion and Conclusion

Filtered probes support the target paper, while wrong-sample probes expose what the filter hides. The reproduction confirms that correct emotion predictions are linearly decodable in many smaller open models after filtering to correct examples. More specifically, the correct subset shows a convergent layer-wise trajectory: curves rise and saturate at mid-to-upper layers. Direct prediction quality must still be reported separately from filtered probe quality. The extension changes the interpretation: linear accessibility is not equivalent to correctness. A wrong hidden-state representation can also be highly linearly organized, but around the model's own erroneous label.

Therefore, filter accuracy and probe accuracy should be interpreted together. Filter accuracy asks whether the model chooses the right label; probe accuracy asks whether hidden states make labels separable after the filtering decision. The dual-curve contrast adds a third question: once the model is wrong, does the hidden state remain human-aligned, or does it consolidate the model's own mistaken label?

We conclude that correct emotion predictions are linearly decodable, and layer-wise heatmaps support a mid-to-upper-layer convergence pattern. However, wrong predictions often encode the model's wrong label: gold-label decodability remains weak or unstable, while model-label decodability rises in upper layers. The main conclusion is the dual-curve contrast emphasized in the latest slides: correct samples converge toward human-aligned emotion representations, while wrong samples diverge toward model-biased erroneous labels. Next: causal interventions and Chinese emotion data.

The experimental platform includes both a local Windows workstation and a server cluster.

## Reference

Tak, A. N., Banayeeanzade, A., Bolourani, A., Kian, M., Jia, R., and Gratch, J. 2025. *Mechanistic Interpretability of Emotion Inference in Large Language Models*. Findings of ACL 2025.
