# CS310 Natural Language Processing

## Assignment 2: Word2vec

**Total points:** 30

### Task
Train a word2vec model using the **skip-gram** architecture and **negative sampling**.

- The corpus data for training is `shakespeare.txt`
- Use the code from **Lab 3** to help you

### Submit
- A modified notebook file `A2_w2v.ipynb`
- Any other Python files your notebook depends on
- Write up the results for **Requirement 3, 4, 5** in a **Word/PDF** document

---

## Requirements

### 1) (5 points)
Implement the data loading and processing pipeline.

- You should re-use and augment the code for `generate_data` and `batchify` functions.

### 2) (5 points)
Implement the `SkipGram` class.

- The key is to implement the computation for **loss** in the `forward` function.
- Make sure the inputs to this function are tensors in correct dimensions.

### 3) (5 points)
Implement the `train` function that runs correctly.

#### a)
Print the loss every *n* intervals (decide *n* by your own observation).

- Include a screenshot of loss change in your write-up.

#### b)
Briefly describe how you determine the training epochs needed.

### 4) (10 points)
Run two rounds of training with two sets of hyper-parameters, respectively.

#### a) Set1
Train with:

- `emb_size = 100`
- `k = 5`
- `window_size = 3`

#### b) Set2
Use your own set of hyper-parameters.

#### c)
Run training with same epochs.

- Save the resulted embeddings.

#### d)
Compare embeddings’ performance on **word-analogy** task, using the evaluation dataset `question-answer-shakespeare.csv`.

- The CSV file has four columns:
  - Word 1
  - Word 2
  - Word 3
  - Word 4
- The task formula is:

  **“Word 1 is to Word 2 as Word 3 is to ?”**

- **Word 4** contains the correct answer.
- Compute the overall accuracy.

Report your findings.

### 5) (5 points)
Save and plot the learned embeddings.

#### a)
Use **Truncated SVD** or **PCA** to reduce the dimension of embeddings for some target words:

- `sister`
- `brother`
- `woman`
- `man`
- `girl`
- `boy`
- `queen`
- `king`

Include the plots in your report.

- You may use other words instead, if you find interesting patterns.