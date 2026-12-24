# NLP - Assignment-I - Code Report

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.03.18

## Neural Network for Chinese Humor Detection

### 1. Overview

In this assignment, I built a neural network based text classification system for Chinese humor detection using the notebook `A1_nn.ipynb`. The implementation follows the notebook structure and reuses the helper utilities from `data_utils.py`, including vocabulary construction, dataset iteration, and map-style dataset conversion.

The assignment requires a basic tokenizer, an improved tokenizer, a neural model based on `nn.EmbeddingBag`, at least two hidden layers in the classifier, and final evaluation with accuracy, precision, recall, and F1. To make the analysis more informative, I implemented and compared three tokenizers instead of reporting only one advanced tokenizer.

### 2. Dataset

The dataset contains 12,677 training examples and 651 test examples. Each sentence is labeled as either `0` for non-humor or `1` for humor.

The label distribution is imbalanced:

- Training set: 9,031 non-humor, 3,646 humor
- Test set: 481 non-humor, 170 humor

Following the notebook setup, the official training set is split into 95% training data and 5% validation data with a fixed random seed (`114514`) for reproducibility:

- Training subset: 12,043 examples
- Validation subset: 634 examples

The official test set is kept unchanged for final evaluation.

### 3. Tokenization Strategies

I compared the following three tokenizers.

#### 3.1 BasicChar

`BasicChar` is the required baseline tokenizer. It keeps only Chinese characters and treats each single Chinese character as one token. All non-Chinese content is discarded.

For the sample sentence shown in the notebook, this tokenizer keeps only Chinese characters and removes punctuation, so the output becomes a pure character sequence.

#### 3.2 PatternChar

`PatternChar` is a stronger character-level tokenizer. Chinese spans are still split into single characters, but consecutive digits, English words, and punctuation symbols are preserved instead of being dropped.

For the same sample sentence, this tokenizer preserves punctuation marks in addition to Chinese characters, so its token sequence is slightly longer than `BasicChar`.

This tokenizer keeps more surface information while still remaining character-based for Chinese text.

#### 3.3 PmiFmmWord

`PmiFmmWord` is the advanced tokenizer used to satisfy the improved-tokenization requirement. It has two stages:

1. A Chinese multi-character lexicon is built from the training set using frequency thresholds and PMI-style filtering.
2. Chinese spans are segmented by forward maximum matching (FMM), while digits, English words, and punctuation are preserved.

In the notebook, the lexicon construction uses:

- bigram minimum frequency: 15
- trigram minimum frequency: 8
- PMI threshold: 4.0
- maximum matching length: 3

For the same sample sentence, the notebook output shows that this tokenizer can merge some multi-character Chinese expressions, such as person names or short lexical units, while still preserving punctuation.

Compared with the previous two tokenizers, this version can capture some meaningful Chinese multi-character words as single units.

### 4. Model

The model is a neural text classifier built with `nn.EmbeddingBag`, which provides a compact bag-of-words style sentence representation from token ids and offsets.

The architecture is:

```text
EmbeddingBag(vocab_size, 128)
-> Linear(128, 128)
-> ReLU
-> Dropout(0.2)
-> Linear(128, 64)
-> ReLU
-> Dropout(0.2)
-> Linear(64, 2)
```

This design satisfies the assignment requirement of using at least two hidden layers after the embedding representation.

The notebook initializes embedding and linear weights with a small uniform range (`[-0.5, 0.5]`) and sets linear biases to zero.

### 5. Training Setup

All tokenizer experiments use the same training pipeline so that the comparison is fair.

- Embedding dimension: 128
- Batch size: 128
- Vocabulary minimum frequency for training: 2
- Number of epochs: 20
- Optimizer: Adam
- Learning rate: `1e-3`
- Weight decay: `1e-4`
- Loss: weighted cross entropy
- Gradient clipping: `0.1`
- Learning rate scheduler: `StepLR`, decay factor `0.8`
- Model selection criterion: best validation F1

Weighted cross entropy is used because the dataset is imbalanced, with substantially fewer humor examples than non-humor examples.

### 6. Tokenizer Comparison Results

The notebook reports the following summary. Here, `Raw Vocab Size` is `len(tokenCounter) + 1`, while `Effective Training Vocab Size (min_freq=2)` is `len(vocab)` for the vocabulary actually used during model training. Both counts include `<unk>`.

| Tokenizer | Raw Vocab Size | Effective Training Vocab Size (min_freq=2) | Avg Token Length | Best Val F1 | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BasicChar | 2687 | 2229 | 17.70 | 0.4898 | 0.5760 | 0.3404 | 0.6647 | 0.4502 |
| PatternChar | 2823 | 2293 | 19.30 | 0.4633 | 0.6114 | 0.3523 | 0.5824 | 0.4390 |
| PmiFmmWord | 3799 | 3233 | 15.35 | 0.4664 | 0.6283 | 0.3831 | 0.6941 | 0.4937 |

For final model selection, the best tokenizer is chosen by the highest validation F1 rather than by test performance. Under this criterion, the selected tokenizer is `BasicChar`.

Final best result:

- Best tokenizer: `BasicChar`
- Raw vocab size: `2687`
- Effective training vocab size (`min_freq=2`): `2229`
- Best validation F1: `0.4898`
- Test accuracy: `0.5760`
- Test precision: `0.3404`
- Test recall: `0.6647`
- Test F1: `0.4502`

Although `PmiFmmWord` achieves the highest test F1 in the comparison table, the test set is used only for final evaluation and not for choosing the tokenizer.

### 7. Discussion

The experimental results show that tokenization has a clear effect on raw token variety, effective training vocabulary size, and downstream classification performance.

`BasicChar` is the simplest tokenizer and gives the smallest vocabulary under both definitions, with raw vocab `2687` and effective training vocab `2229`. Under the 20-epoch setting, it achieves the highest validation F1, `0.4898`, so it is selected as the final tokenizer for model selection. Its final test F1 is `0.4502`.

`PatternChar` increases the raw vocab size from `2687` to `2823`, but the effective training vocab size only increases from `2229` to `2293` after applying `min_freq=2`. After extending training to 20 epochs its final test F1 is `0.4390`, lower than the other two settings. This suggests that preserving punctuation, digits, and English tokens is useful, but this tokenizer still lacks the ability to represent multi-character Chinese words directly.

`PmiFmmWord` produces the largest vocabulary under both definitions, with raw vocab `3799` and effective training vocab `3233`, because it preserves richer token types and also introduces multi-character Chinese words. Even though the average tokenized sentence becomes shorter (`15.35` tokens on average), the representation is more informative. In the post-hoc comparison, this tokenizer achieves the highest test performance, with test accuracy `0.6283`, test recall `0.6941`, and test F1 `0.4937`. However, it is not selected as the final tokenizer because tokenizer selection is based on validation F1 rather than test performance.

This raw-versus-effective distinction matters because advanced tokenizers can create many additional token types, but some of that extra variety appears too rarely to survive the `min_freq=2` filter. As a result, a tokenizer may increase raw token variety substantially while increasing the actual training vocabulary by a different amount.

Another useful observation is that increasing the number of epochs from 10 to 20 does not improve every tokenizer equally. `BasicChar` benefits noticeably, while `PatternChar` and `PmiFmmWord` show more limited validation gains after the mid training stage. This suggests that 20 epochs is a safer training budget than 10 epochs for this assignment, because it reduces the risk of stopping too early, while checkpoint selection by validation F1 prevents later epochs from directly harming final test performance.

Overall, the results indicate that better tokenization does not simply mean longer token sequences. A stronger tokenizer should preserve useful patterns while also grouping meaningful Chinese word units together. In this assignment, validation-based selection chooses `BasicChar` as the final tokenizer, while the retrospective test comparison shows that `PmiFmmWord` attains the highest test F1. This difference is exactly why the test set should be reserved for final evaluation rather than for model selection.

### 8. Conclusion

This assignment implements a complete neural network pipeline for Chinese humor detection based on `nn.EmbeddingBag`. The final system satisfies all required components:

1. a basic single-character Chinese tokenizer,
2. an improved tokenizer,
3. a neural classifier with at least two hidden layers,
4. validation-based model selection,
5. and final evaluation with accuracy, precision, recall, and F1.

Using validation F1 as the selection criterion, `BasicChar` is chosen as the final tokenizer for the submitted system. In the final notebook run, this setting has raw vocab size `2687`, effective training vocab size `2229`, test accuracy `0.5760`, test precision `0.3404`, test recall `0.6647`, and test F1 `0.4502`. At the same time, the comparison table shows that `PmiFmmWord` obtains the highest test F1 (`0.4937`), which suggests that richer word-level tokenization can still improve generalization on this split. The updated 20-epoch experiment also supports using a slightly longer training schedule, because some settings, especially the basic baseline, still improved after the first 10 epochs.
