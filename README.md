# Word2Vec in Pure NumPy (SGNS)

This repository contains a pure NumPy implementation of Word2Vec, specifically the **Skip-gram with Negative Sampling (SGNS)** architecture. It was built from scratch without any high-level machine learning frameworks (like PyTorch or TensorFlow) to demonstrate a deep understanding of neural network optimization, backpropagation, and matrix calculus.

## Features
* **Pure NumPy Engine:** Forward pass, binary cross-entropy loss, and stochastic gradient descent implemented using bare-metal linear algebra.
* **Skip-gram Architecture:** Predicts context words given a center word using a sliding window.
* **Negative Sampling Optimization:** Replaces the computationally expensive Softmax bottleneck with binary classification against $K$ negative samples.
* **Unigram Distribution Optimization:** Implements the classic $3/4$ power transformation for negative sampling to suppress overly common words.

## Project Structure
* `data_loader.py`: Downloads the `text8` dataset, builds the vocabulary, generates sliding-window context pairs, and calculates negative sampling probabilities.
* `word2vec.py`: Contains the `SGNS` model class, including the core math for the forward pass, loss calculation, and sparse gradient updates.
* `train.py`: The main execution loop. Glues data loading and model training together, saving the final dense vectors.
* `eval.py`: Calculates Cosine Similarity across the learned embedding space to demonstrate semantic relationships.

## How to Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```
**2. Train the model:**

(Note: By default, this trains on the first 500,000 words of the text8 dataset for 1 epoch to allow for quick testing on CPUs).
```bash
python3 train.py
```

**3. Evaluate the embeddings:**
```bash
python3 eval.py
```

## Mathematical Derivations

The core of this implementation relies on calculating partial derivatives for the Binary Cross-Entropy loss.

Let $v_c$ be the center word vector, $u_o$ be the true context word vector, and $u_k$ be the $K$ negative sample vectors. Using the standard Sigmoid function $\sigma(x) = \frac{1}{1+e^{-x}}$, the objective function (Loss) for a single training pair is:

$$J = -\log(\sigma(u_o^Tv_c)) - \sum_{k=1}^{K}\log(\sigma(-u_k^Tv_c))$$

To optimize the weights using Stochastic Gradient Descent, we apply the chain rule to derive the gradients with respect to each vector:

**1. Gradient w.r.t true context vector ($u_o$):**

$$\frac{\partial J}{\partial u_o} = (\sigma(u_o^T v_c) - 1)v_c$$

**2. Gradient w.r.t negative context vectors ($u_k$):**

$$\frac{\partial J}{\partial u_k} = \sigma(u_k^T v_c)v_c$$

**3. Gradient w.r.t center vector ($v_c$):**

$$ \frac{\partial J}{\partial v_c} = (\sigma(u_o^Tv_c)-1)u_o + \sum^K_{k=1} \sigma(u_k^Tv_c)u_k$$

These gradients are implemented as sparse matrix updates in `word2vec.py` to ensure computational efficiency.

## Sample Results

After training on a 500k word slice of the `text8` dataset for just 1 epoch, the model successfully captures strong semantic and syntactic clusters:

- **'first'** -> last (0.82), next (0.75), previous (0.75), fourth (0.74)

- **'american'** -> revolutionary (0.80), civil (0.79), association (0.79), russian (0.78)

- **'war'** -> civil (0.78), trojan (0.75), revolution (0.73), victory (0.73)