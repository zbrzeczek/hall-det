## Word2Vec in pure NumPy

This repository contains a minimal implementation of **skip-gram word2vec with negative sampling** written with **NumPy**.

### What is implemented

- **Text preprocessing**: tokenization, vocabulary building, mapping words to integer IDs.
- **Skip-gram objective**: center word predicts surrounding context words within a fixed window.
- **Negative sampling**: for each positive (center, context) pair, several negative examples are drawn.
- **Forward pass**: dot product between input and output embeddings, passed through a sigmoid.
- **Loss**: binary cross-entropy for positive and negative examples.
- **Gradients and updates**: analytical gradients for the embeddings and SGD parameter updates.

### Requirements
- Python 3.8+
- NumPy
You can install the Python dependencies with:
```bash
pip install -r requirements.txt
```
### How to run

From the project root:

```bash
python main.py
```

You will be prompted to provide the path to a `.txt` file. If you leave it blank, a small built-in sample text will be used.

After training finishes, you can type a word to see the most similar words in the learned embedding space (based on cosine similarity).

### Files

- `main.py`: core implementation (preprocessing, training loop, similarity queries).
- `README.md`: this description.

### Notes for reviewers

- The implementation uses the standard **skip-gram with negative sampling** formulation.
- The gradient step is based on the identity that for sigmoid + binary cross-entropy the derivative of the loss with respect to the score is \( \hat{y} - y \).
- Two embedding matrices are learned: one for input (center) words and one for output (context) words.

