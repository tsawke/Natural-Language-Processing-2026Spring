# NLP - Assignment II - Code Report

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.03.27

## 1. Experimental Setup

### 1.1 Data processing

I used the provided `shakespeare.txt` corpus together with the provided `utils.py` vocabulary reader.

To improve vocabulary consistency, I cleaned the training corpus before building the vocabulary:

- converted English text to lowercase
- removed punctuation during tokenization
- kept alphabetic tokens and contractions consistently

For example, `Citizen:` becomes `citizen`, so the training vocabulary is cleaner and matches the normalized analogy lookup better.

I also kept `min_count = 1`, so no cleaned token is filtered out by the minimum-frequency threshold. This is important for the word-analogy task because vocabulary coverage is a major bottleneck on a small corpus.

After preprocessing:

- Total tokens in the cleaned corpus: 203839
- Filtered tokens kept for training: 203839
- Vocabulary size after filtering: 12373
- Number of non-empty filtered lines: 32777

To satisfy Requirement 1, I re-used and augmented the Lab 3 style pipeline in two functions:

- `generate_data(...)` creates skip-gram training triples `(center, outside, negative_samples)` from each sentence
- `batchify(...)` groups the triple stream into tensor mini-batches for training

I preserved line boundaries, so context windows do not cross unrelated Shakespeare lines.

### 1.2 Model

The model is the standard **Skip-gram with Negative Sampling (SGNS)** model with two embedding matrices:

- input embedding matrix \(V\)
- output embedding matrix \(U\)

For one training triple \((c, o, n_1, \dots, n_k)\), the loss is

\[
\mathcal{L} = -\log \sigma(v_c^\top u_o) - \sum_{i=1}^{k} \log \sigma(-v_c^\top u_{n_i}).
\]

I implemented the `forward()` function to return the mean SGNS loss for each mini-batch and optimized the model with `SparseAdam`.

### 1.3 Epoch selection

I used **3 epochs for both settings**.

Reasoning:

1. The instructor's updated recommendation suggested `epochs = 3`.
2. I monitored the loss every **50 mini-batches** and verified that the loss decreases clearly across training.
3. Since the loss curve is already going down steadily within 3 epochs, this setting gives a reasonable tradeoff between runtime and convergence while keeping the comparison fair across both hyperparameter sets.

## 2. Requirement 3: Training Loss

The notebook prints loss every **50 batch intervals** during training. The saved loss plots are based on these interval-averaged losses, while the numeric sequences reported below are the epoch-average losses. Both views show a clear downward training trend, which is the key training signal required by the assignment.

### Set 1

- Hyperparameters: `emb_size = 100`, `k = 5`, `window_size = 3`, `epochs = 3`
- Epoch-average loss: `2.8289 -> 2.4967 -> 2.3452`

![](a2_outputs/set1_loss.svg)

### Set 2

- Hyperparameters: `emb_size = 150`, `k = 15`, `window_size = 5`, `epochs = 3`
- Epoch-average loss: `4.6085 -> 3.8125 -> 3.6307`

![](a2_outputs/set2_loss.svg)

### Observation

Both settings show a clear downward training trend. Even though Set 2 starts from a larger loss because it uses a larger embedding size, more negative samples, and a wider context window, its loss still decreases consistently across the 3 epochs.

## 3. Requirement 4: Two Training Rounds and Analogy Evaluation

### 3.1 Settings used

#### Set 1

- `emb_size = 100`
- `k = 5`
- `window_size = 3`
- `epochs = 3`

This exactly follows the required setting from the assignment handout.

#### Set 2

- `emb_size = 150`
- `k = 15`
- `window_size = 5`
- `epochs = 3`

This follows the instructor's updated recommended hyperparameters for improving analogy performance.

### 3.2 Analogy accuracy

The updated grading standard uses **topn = 5** when checking the most similar candidates. Therefore, I evaluate an analogy as correct if the ground-truth word appears in the top-5 predictions after excluding the three query words. Before vocabulary lookup, I normalize the analogy words with the same lowercase-and-punctuation-cleaning rule used for the training corpus.

Because the cleaned training vocabulary and the normalized analogy lookup are fully consistent, coverage is now 100%.

| Setting | Top-n | Covered / Total | Coverage | Correct | Overall Accuracy | Covered Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Set 1 | 5 | 2594 / 2594 | 100.00% | 19 | 0.73% | 0.73% |
| Set 2 | 5 | 2594 / 2594 | 100.00% | 35 | 1.35% | 1.35% |

### 3.3 Findings

1. **Set 2 performs better than Set 1 on the word-analogy task**.
2. Under the updated `topn = 5` grading standard, **Set 2 reaches 1.35% overall accuracy**, which is above the instructor's expected 1% level.
3. Compared with the earlier lower-accuracy version, the improvement comes from three changes: cleaner preprocessing, full vocabulary coverage with `min_count = 1`, and evaluation under the instructor's updated `topn = 5` grading standard, together with stronger hyperparameters for Set 2.
4. Since coverage is 100%, the overall accuracy and covered accuracy are identical in this run.

## 4. Requirement 5: Save and Plot the Learned Embeddings

I saved the learned embeddings for **both settings** in `gensim`-compatible text format.

For visualization, I projected the required target words into 2D with **Truncated SVD**:

- `sister`
- `brother`
- `woman`
- `man`
- `girl`
- `boy`
- `queen`
- `king`

All eight target words are available after the cleaned preprocessing pipeline.

### Set 1 projection

![](a2_outputs/set1_svd.svg)

### Set 2 projection

![](a2_outputs/set2_svd.svg)

### Observation

The 2D projections show some semantic grouping, but the structure is not perfectly clean. Several words are still mixed together or only loosely separated, which is expected because the model is trained on the relatively small `shakespeare.txt` corpus and the embeddings are further compressed from 100/150 dimensions down to 2D with Truncated SVD. Even so, the Set 2 projection appears slightly more coherent overall, which is consistent with its higher analogy accuracy.

## 5. Conclusion

This assignment now includes the full requested Word2vec pipeline:

- data loading and preprocessing
- `generate_data` / `batchify` based training pipeline
- SGNS loss in the `SkipGram` model
- interval loss logging during training
- two-round hyperparameter comparison
- analogy evaluation under the instructor's updated `topn = 5` grading standard
- embedding export
- 2D visualization

Among the two settings tested here, **Set 2 (`emb_size=150, k=15, window_size=5`) performed best**, reaching **1.35% overall accuracy** on the analogy benchmark while still showing a clearly decreasing loss curve during training.
