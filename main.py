import numpy as np
import re
import random

EMBEDDINGS = 100
NEGATIVE_SAMPLES = 3
WINDOW_SIZE = 2
EPOCHS = 30
LEARNING_RATE = 0.02

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Compute Binary Cross-Entropy using NumPy
def binary_cross_entropy(y_true, y_pred):
    eps = 1e-9
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def get_neg_samples(target_word_id, vocab_size, negative_samples = 3):
    samples = []
    while len(samples) < negative_samples:
        word = np.random.randint(0, vocab_size)
        if word != target_word_id:
            samples.append(word)

    return samples

def process(texts):
    # we want to process the text into separate sententces and inside separate words - [[word1, word2] , [word1, word2]]
    tokens = re.findall(r"\w+", texts.lower())
    vocab = sorted(set(tokens))

    # Skip - gram
    # creating pairs of words with id (both left and rigth)
    word_to_id = {w:i for i, w in enumerate(vocab)}
    id_to_word = {i:w for i, w in enumerate(vocab)}
    # corpus are the main ids
    corpus = [word_to_id[w] for w in tokens]

    return word_to_id, id_to_word, corpus

def make_pairs(corpus, window_size = 2):
    # this function creates a pairs of 2 words in a vector to the left and rigth of our main (center) word that we predict from
    pairs = []
    for i, center in enumerate(corpus):
        for j in range(-window_size, window_size+1):
            if j == 0:
                continue

            index = i + j
            if 0 <= index < len(corpus):
                context = corpus[index]
                pairs.append((center, context))

    return pairs

def cosine_similarity(x, y):
    base = np.linalg.norm(x) * np.linalg.norm(y)
    if base == 0:
        return 0.0
    return np.dot(x, y) / base

def read_file(name):
    # function to read the text files
    try:
        with open(name, "r") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading {name}: {e}")
        return ""


def most_similar(word, W_in, word_to_id, id_to_word, top=5):
    if word not in word_to_id:
        return []
    
    word_id = word_to_id[word]
    vec = W_in[word_id]
    similarities = []

    for i in range(len(word_to_id)):
        if i == word_id:
            continue
        similarities.append((id_to_word[i], cosine_similarity(vec, W_in[i])))

    similarities.sort(key=lambda x: -x[1])
    return similarities[:top]


def train(W_in, W_out, pairs, vocab_size, negative_samples, learning_rate):
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        print(f"epoch : {epoch}")
        random.shuffle(pairs)

        # 3/4 are "fake pairs" - negative sampling, so the model has the example of bas as well
        for center, context in pairs:
            # already it has label ((center, context), 1)
            training_pairs = [((center, context), 1)]

            for neg in get_neg_samples(context, vocab_size, negative_samples): # here idk if context or center
                training_pairs.append(((center, neg), 0))

            for (center_id, context_id), label in training_pairs:
                v_center  = W_in[center_id]
                v_context  = W_out[context_id]

                score = np.dot(v_center, v_context)
                pred = sigmoid(score) # tutaj zrobione z liczb probability czyli skala 0-1
                loss = binary_cross_entropy(label, pred)

                error = pred - label
                # gradient descent
                grad_center = error * v_context
                grad_context = error * v_center

                W_in[center_id] -= learning_rate * grad_center
                W_out[context_id] -= learning_rate * grad_context

                epoch_loss += loss

        avg_loss = epoch_loss / (len(pairs) * (1 + negative_samples))
        print(f"Epoch {epoch + 1}/{EPOCHS}, avg loss: {avg_loss:.4f}")

    return W_in, W_out


sample_text = """
we are what we repeatedly do excellence then is not an act but a habit
the only true wisdom is in knowing you know nothing
to know what you know and what you do not know that is true knowledge
"""

if __name__ == "__main__":
    file_path = input("Input path to txt file to teach model, or leave blank to use the sample text: \n")
    if file_path != "":
        text = read_file(file_path)
    else:
        text = sample_text

    wti, itw, corpus = process(text)
    V = len(wti)
    pairs = make_pairs(corpus, 2)

    # two random matrices of weights for each one-hot word vector
    W_in = np.random.randn(V, EMBEDDINGS) * 0.1
    W_out = np.random.randn(V, EMBEDDINGS)  * 0.1

    W_in_trained, W_out_trained = train(W_in, W_out, pairs, V, NEGATIVE_SAMPLES, LEARNING_RATE)


    word = input("give a word to give most similar: \n")
    if word not in wti:
        print(f"Word {word} not found in vocabulary")
        exit()

    results = most_similar(word, W_in_trained, wti, itw)
    print(f"Most similar words to {word}:")
    for rank, (w, p) in enumerate(results, start=1):
        print(f"{rank:2d}. {w:<15}  similarity = {p:.4f}")