# NLP - Assignment-II - Written

**Name:** Anonymous

**Student ID:** REDACTED

**Date:** 2026.03.27

## Problem Setup

We consider the **Skip-Gram** model with **naive softmax**.

Given a center word $c$ and an outside word $o$, the model defines the conditional probability

$$
P(o \mid c)
=
\frac{\exp(\mathbf{u}_o^\top \mathbf{v}_c)}
{\sum_{w \in \text{Vocab}} \exp(\mathbf{u}_w^\top \mathbf{v}_c)}.
$$

Here:

- $\mathbf{v}_c \in \mathbb{R}^d$ is the **center word vector** of the center word $c$;
- $\mathbf{u}_w \in \mathbb{R}^d$ is the **outside word vector** of word $w$;
- $\mathbf{U} \in \mathbb{R}^{d \times |V|}$ is the matrix whose $w$-th column is $\mathbf{u}_w$.

Let:

- $\mathbf{y} \in \mathbb{R}^{|V|}$ denote the **true distribution**;
- $\hat{\mathbf{y}} \in \mathbb{R}^{|V|}$ denote the **predicted distribution**.

Since the true outside word is $o$, the true distribution $\mathbf{y}$ is a **one-hot vector**, i.e.,

$$
y_w=
\begin{cases}
1, & w=o, \\
0, & w\ne o.
\end{cases}
$$

The predicted distribution is given by softmax:

$$
\hat{y}_w
=
P(w \mid c)
=
\frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}
{\sum_{x \in \text{Vocab}} \exp(\mathbf{u}_x^\top \mathbf{v}_c)}.
$$

The **cross-entropy loss** is

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\sum_{w \in \text{Vocab}} y_w \log \hat{y}_w.
$$

We now derive the required results step by step.

---

## 1. Show that $J(\mathbf{y},\hat{\mathbf{y}}) = -\log(\hat{y}_o)$

Starting from the definition of the cross-entropy loss,

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\sum_{w \in \text{Vocab}} y_w \log \hat{y}_w.
$$

Because $\mathbf{y}$ is a one-hot vector, only the component corresponding to the true outside word $o$ is equal to 1, and all other components are 0. Therefore,

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\left(
y_o \log \hat{y}_o
+
\sum_{w \ne o} y_w \log \hat{y}_w
\right).
$$

Using

$$
y_o = 1, \qquad y_w = 0 \text{ for } w \ne o,
$$

we get

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\left(
1 \cdot \log \hat{y}_o
+
\sum_{w \ne o} 0 \cdot \log \hat{y}_w
\right).
$$

Hence,

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\log \hat{y}_o.
$$

So the result is

$$
\boxed{
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\log(\hat{y}_o)
}.
$$

### Explanation

This result follows from the fact that in a one-hot target distribution, only the correct class contributes to the cross-entropy loss. Therefore, the loss is simply the negative log-probability assigned to the true outside word.

---

## 2. Compute $\frac{\partial J}{\partial \mathbf{v}_c}$ in terms of $\mathbf{y}$, $\hat{\mathbf{y}}$, and $\mathbf{U}$

We start from the loss:

$$
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\sum_{w} y_w \log \hat{y}_w.
$$

Using the definition of $\hat{y}_w$,

$$
\hat{y}_w
=
\frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}
{\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)}.
$$

Taking logarithm on both sides,

$$
\log \hat{y}_w
=
\log \left(
\frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}
{\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)}
\right)
=
\mathbf{u}_w^\top \mathbf{v}_c
-
\log \left(
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)
\right).
$$

Substitute this back into the loss:

$$
J
=
-\sum_w y_w
\left[
\mathbf{u}_w^\top \mathbf{v}_c
-
\log \left(
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)
\right)
\right].
$$

Expanding the summation gives

$$
J
=
-\sum_w y_w \mathbf{u}_w^\top \mathbf{v}_c
+
\sum_w y_w
\log \left(
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)
\right).
$$

Notice that the logarithm term does not depend on $w$, so it can be factored out:

$$
J
=
-\sum_w y_w \mathbf{u}_w^\top \mathbf{v}_c
+
\left(\sum_w y_w\right)
\log \left(
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)
\right).
$$

Since $\mathbf{y}$ is a probability distribution,

$$
\sum_w y_w = 1.
$$

Thus,

$$
J
=
-\sum_w y_w \mathbf{u}_w^\top \mathbf{v}_c
+
\log \left(
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)
\right).
$$

Now differentiate with respect to $\mathbf{v}_c$.

### Derivative of the first term

$$
\frac{\partial}{\partial \mathbf{v}_c}
\left(
-\sum_w y_w \mathbf{u}_w^\top \mathbf{v}_c
\right)
=
-\sum_w y_w
\frac{\partial}{\partial \mathbf{v}_c}
(\mathbf{u}_w^\top \mathbf{v}_c).
$$

Since

$$
\frac{\partial}{\partial \mathbf{v}_c}
(\mathbf{u}_w^\top \mathbf{v}_c)
=
\mathbf{u}_w,
$$

we obtain

$$
\frac{\partial}{\partial \mathbf{v}_c}
\left(
-\sum_w y_w \mathbf{u}_w^\top \mathbf{v}_c
\right)
=
-\sum_w y_w \mathbf{u}_w.
$$

### Derivative of the second term

Let

$$
S
=
\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c).
$$

Then

$$
\frac{\partial}{\partial \mathbf{v}_c} \log S
=
\frac{1}{S}
\frac{\partial S}{\partial \mathbf{v}_c}.
$$

Now compute $\frac{\partial S}{\partial \mathbf{v}_c}$:

$$
\frac{\partial S}{\partial \mathbf{v}_c}
=
\sum_x
\frac{\partial}{\partial \mathbf{v}_c}
\exp(\mathbf{u}_x^\top \mathbf{v}_c).
$$

Using the chain rule,

$$
\frac{\partial}{\partial \mathbf{v}_c}
\exp(\mathbf{u}_x^\top \mathbf{v}_c)
=
\exp(\mathbf{u}_x^\top \mathbf{v}_c)\,
\frac{\partial}{\partial \mathbf{v}_c}
(\mathbf{u}_x^\top \mathbf{v}_c)
=
\exp(\mathbf{u}_x^\top \mathbf{v}_c)\,\mathbf{u}_x.
$$

Therefore,

$$
\frac{\partial S}{\partial \mathbf{v}_c}
=
\sum_x
\exp(\mathbf{u}_x^\top \mathbf{v}_c)\,\mathbf{u}_x.
$$

So,

$$
\frac{\partial}{\partial \mathbf{v}_c} \log S
=
\frac{1}{\sum_x \exp(\mathbf{u}_x^\top \mathbf{v}_c)}
\sum_x
\exp(\mathbf{u}_x^\top \mathbf{v}_c)\,\mathbf{u}_x.
$$

Recognize that

$$
\frac{\exp(\mathbf{u}_x^\top \mathbf{v}_c)}
{\sum_j \exp(\mathbf{u}_j^\top \mathbf{v}_c)}
=
\hat{y}_x.
$$

Hence,

$$
\frac{\partial}{\partial \mathbf{v}_c} \log S
=
\sum_x \hat{y}_x \mathbf{u}_x.
$$

### Combine the two parts

Therefore,

$$
\frac{\partial J}{\partial \mathbf{v}_c}
=
\sum_x \hat{y}_x \mathbf{u}_x
-
\sum_w y_w \mathbf{u}_w.
$$

Using the same dummy index for both sums,

$$
\frac{\partial J}{\partial \mathbf{v}_c}
=
\sum_w (\hat{y}_w - y_w)\mathbf{u}_w.
$$

Since the columns of $\mathbf{U}$ are exactly the vectors $\mathbf{u}_w$, we can write this in matrix form as

$$
\boxed{
\frac{\partial J}{\partial \mathbf{v}_c}
=
\mathbf{U}(\hat{\mathbf{y}}-\mathbf{y})
}.
$$

---

## 3. Compute $\frac{\partial J}{\partial \mathbf{u}_w}$ in terms of $\mathbf{y}$, $\hat{\mathbf{y}}$, and $\mathbf{v}_c$

We again start from

$$
J
=
-\sum_i y_i \mathbf{u}_i^\top \mathbf{v}_c
+
\log \left(
\sum_j \exp(\mathbf{u}_j^\top \mathbf{v}_c)
\right).
$$

Now differentiate with respect to a particular outside word vector $\mathbf{u}_w$.

### Derivative of the first term

Only the term with index $i=w$ depends on $\mathbf{u}_w$, so

$$
\frac{\partial}{\partial \mathbf{u}_w}
\left(
-\sum_i y_i \mathbf{u}_i^\top \mathbf{v}_c
\right)
=
-y_w
\frac{\partial}{\partial \mathbf{u}_w}
(\mathbf{u}_w^\top \mathbf{v}_c).
$$

Since

$$
\frac{\partial}{\partial \mathbf{u}_w}
(\mathbf{u}_w^\top \mathbf{v}_c)
=
\mathbf{v}_c,
$$

we get

$$
\frac{\partial}{\partial \mathbf{u}_w}
\left(
-\sum_i y_i \mathbf{u}_i^\top \mathbf{v}_c
\right)
=
-y_w \mathbf{v}_c.
$$

### Derivative of the second term

Let

$$
S
=
\sum_j \exp(\mathbf{u}_j^\top \mathbf{v}_c).
$$

Then

$$
\frac{\partial}{\partial \mathbf{u}_w} \log S
=
\frac{1}{S}
\frac{\partial S}{\partial \mathbf{u}_w}.
$$

Now only the term with index $j=w$ depends on $\mathbf{u}_w$, so

$$
\frac{\partial S}{\partial \mathbf{u}_w}
=
\frac{\partial}{\partial \mathbf{u}_w}
\exp(\mathbf{u}_w^\top \mathbf{v}_c).
$$

Using the chain rule,

$$
\frac{\partial}{\partial \mathbf{u}_w}
\exp(\mathbf{u}_w^\top \mathbf{v}_c)
=
\exp(\mathbf{u}_w^\top \mathbf{v}_c)\,
\frac{\partial}{\partial \mathbf{u}_w}
(\mathbf{u}_w^\top \mathbf{v}_c)
=
\exp(\mathbf{u}_w^\top \mathbf{v}_c)\,\mathbf{v}_c.
$$

Therefore,

$$
\frac{\partial}{\partial \mathbf{u}_w} \log S
=
\frac{\exp(\mathbf{u}_w^\top \mathbf{v}_c)}
{\sum_j \exp(\mathbf{u}_j^\top \mathbf{v}_c)}
\mathbf{v}_c
=
\hat{y}_w \mathbf{v}_c.
$$

### Combine the two parts

So,

$$
\frac{\partial J}{\partial \mathbf{u}_w}
=
\hat{y}_w \mathbf{v}_c - y_w \mathbf{v}_c
=
(\hat{y}_w - y_w)\mathbf{v}_c.
$$

Thus, the general formula is

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_w}
=
(\hat{y}_w - y_w)\mathbf{v}_c
}.
$$

### Required cases

#### Case 1: $w=o$

Since $y_o = 1$,

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_o}
=
(\hat{y}_o - 1)\mathbf{v}_c
}.
$$

#### Case 2: $w\ne o$

Since $y_w = 0$,

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_w}
=
\hat{y}_w \mathbf{v}_c,
\qquad w\ne o
}.
$$

---

## Final Answers

$$
\boxed{
J(\mathbf{y}, \hat{\mathbf{y}})
=
-\log(\hat{y}_o)
}
$$

$$
\boxed{
\frac{\partial J}{\partial \mathbf{v}_c}
=
\mathbf{U}(\hat{\mathbf{y}}-\mathbf{y})
}
$$

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_w}
=
(\hat{y}_w-y_w)\mathbf{v}_c
}
$$

with

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_o}
=
(\hat{y}_o-1)\mathbf{v}_c
}
$$

and

$$
\boxed{
\frac{\partial J}{\partial \mathbf{u}_w}
=
\hat{y}_w \mathbf{v}_c,
\qquad w\ne o
}.
$$

---

## Intuition

The gradient with respect to the center vector $\mathbf{v}_c$ is a weighted combination of all outside vectors, where the weights are the prediction errors $\hat{\mathbf{y}}-\mathbf{y}$.

The gradient with respect to each outside vector $\mathbf{u}_w$ is proportional to the center vector $\mathbf{v}_c$:

- for the true outside word, the model pulls $\mathbf{u}_o$ closer to $\mathbf{v}_c$;
- for incorrect outside words, the model pushes their vectors away from $\mathbf{v}_c$.

This matches the objective of the Skip-Gram model: making the correct outside word more likely and incorrect words less likely.