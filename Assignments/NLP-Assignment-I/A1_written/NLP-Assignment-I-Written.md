# NLP - Assignment-I - Written

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.03.18

## 0. Given

For a softmax layer with output size \(k\), the logit of unit \(i\) is \(z_i\), and the output is

$$
o_i = \frac{e^{z_i}}{\sum_{j=1}^{k} e^{z_j}}
$$

The cross-entropy loss for prediction \(\hat{y} = [o_1,\dots,o_k]\) and one-hot ground truth \(y = [y_1,\dots,y_k]\) is

$$
L_{CE} = -\sum_{i=1}^{k} y_i \log o_i
$$

We need to show:

1. When \(k=2\), this is equivalent to binary cross-entropy (BCE).
2. The gradient with respect to \(z_i\), i.e. \(\frac{\partial L}{\partial z_i}\).

---

## 1. Show that when \(k=2\), the loss is equivalent to BCE

When \(k=2\), the output vector is

$$
[o_1, o_2]
$$

and since softmax outputs sum to 1,

$$
o_1 + o_2 = 1
$$

For a binary classification problem, the one-hot label can only be one of the following:

- Class 1: \(y = [1,0]\)
- Class 2: \(y = [0,1]\)

Let us use a single binary target variable \(y \in \{0,1\}\), and let \(o_1\) be the predicted probability for class 1. Then:

$$
o_2 = 1 - o_1
$$

and the label vector can be written as

$$
[y_1, y_2] = [y, 1-y]
$$

Substitute this into the multiclass cross-entropy loss:

$$
L_{CE} = -\sum_{i=1}^{2} y_i \log o_i
$$

So,

$$
L_{CE} = -y_1 \log o_1 - y_2 \log o_2
$$

Using \(y_1 = y\), \(y_2 = 1-y\), and \(o_2 = 1-o_1\), we get

$$
L_{CE} = -y \log o_1 - (1-y)\log(1-o_1)
$$

This is exactly the binary cross-entropy loss:

$$
L_{BCE} = -y \log(\hat{y}) - (1-y)\log(1-\hat{y})
$$

if we identify

$$
\hat{y} = o_1
$$

Hence, when \(k=2\), the softmax cross-entropy loss is equivalent to BCE.

---

## 2. Compute the gradient \(\frac{\partial L}{\partial z_i}\)

We want to compute the gradient of

$$
L = -\sum_{m=1}^{k} y_m \log o_m
$$

with respect to \(z_i\), where

$$
o_m = \frac{e^{z_m}}{\sum_{j=1}^{k} e^{z_j}}
$$

### Step 1: Rewrite the loss

Take the logarithm of \(o_m\):

$$
\log o_m = \log \left( \frac{e^{z_m}}{\sum_{j=1}^{k} e^{z_j}} \right)
= z_m - \log\left(\sum_{j=1}^{k} e^{z_j}\right)
$$

So the loss becomes

$$
L = -\sum_{m=1}^{k} y_m \left( z_m - \log\left(\sum_{j=1}^{k} e^{z_j}\right) \right)
$$

Expand it:

$$
L = -\sum_{m=1}^{k} y_m z_m + \sum_{m=1}^{k} y_m \log\left(\sum_{j=1}^{k} e^{z_j}\right)
$$

Since \(\log\left(\sum_{j=1}^{k} e^{z_j}\right)\) does not depend on \(m\), we can factor it out:

$$
L = -\sum_{m=1}^{k} y_m z_m + \left(\sum_{m=1}^{k} y_m\right)\log\left(\sum_{j=1}^{k} e^{z_j}\right)
$$

Because \(y\) is one-hot encoded,

$$
\sum_{m=1}^{k} y_m = 1
$$

Thus,

$$
L = -\sum_{m=1}^{k} y_m z_m + \log\left(\sum_{j=1}^{k} e^{z_j}\right)
$$

---

### Step 2: Differentiate with respect to \(z_i\)

Differentiate the first term:

$$
\frac{\partial}{\partial z_i}\left(-\sum_{m=1}^{k} y_m z_m\right) = -y_i
$$

Now differentiate the second term:

$$
\frac{\partial}{\partial z_i}\log\left(\sum_{j=1}^{k} e^{z_j}\right)
= \frac{1}{\sum_{j=1}^{k} e^{z_j}} \cdot \frac{\partial}{\partial z_i}\left(\sum_{j=1}^{k} e^{z_j}\right)
$$

Only the \(i\)-th term depends on \(z_i\), so

$$
\frac{\partial}{\partial z_i}\left(\sum_{j=1}^{k} e^{z_j}\right) = e^{z_i}
$$

Therefore,

$$
\frac{\partial}{\partial z_i}\log\left(\sum_{j=1}^{k} e^{z_j}\right)
= \frac{e^{z_i}}{\sum_{j=1}^{k} e^{z_j}}
= o_i
$$

Combine both parts:

$$
\frac{\partial L}{\partial z_i} = -y_i + o_i
$$

So the final result is

$$
\boxed{\frac{\partial L}{\partial z_i} = o_i - y_i}
$$

---

## Final Answers

### (1) Equivalence to BCE when \(k=2\)

$$
\boxed{L_{CE} = -y\log(\hat{y}) - (1-y)\log(1-\hat{y})}
$$

So softmax cross-entropy is equivalent to binary cross-entropy when there are only two classes.

### (2) Gradient with respect to \(z_i\)

$$
\boxed{\frac{\partial L}{\partial z_i} = o_i - y_i}
$$

This is the standard gradient of softmax + cross-entropy.