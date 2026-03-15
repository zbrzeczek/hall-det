import numpy as np
import re
import random

VOCAB_SIZE = 40000
EMBEDDINGS = 100
NEGATIVE_SAMPLES = 3
WINDOW_SIZE = 2
EPOCHS = 30

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Compute Binary Cross-Entropy using NumPy
def binary_cross_entropy(y_true, y_pred):
    eps = 1e-9
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def get_neg_samples(target_word, vocab_size, negative_sam = 3):
    samples = []
    while len(samples) < negative_sam:
        word = np.random.randint(0, vocab_size)
        if word != target_word:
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

def cosine_similiarity(x, y):
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

def read_file(name):
    # function to read the text files
    try:
        with open(name, "r") as f:
            return f.read()
    except:
        return ""


def most_similar(word, wti, itw, top=5):
    if word not in wti:
        return []
    
    wid = wti[word]
    vec = W_in[wid]
    sim = []

    for i in range(len(wti)):
        if i == wid:
            continue
        sim.append((itw[i], cosine_similiarity(vec, W_in[i])))

    sim.sort(key=lambda x: -x[1])
    return sim[:top]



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

    loss_val = 0.0
    learning_rate = 0.02

    for epoch in range(EPOCHS):
        print(f"epoch : {epoch}")
        random.shuffle(pairs)

        # 3/4 are "fake pairs" - negative sampling, so the model has the example of bas as well
        for center, context in pairs:
            # already it has label ((center, context), 1)
            training_pairs = [((center, context), 1)]

            for neg in get_neg_samples(center, V, NEGATIVE_SAMPLES): # here idk if context or center
                training_pairs.append(((center, neg), 0))

            for pair, label in training_pairs:
                center_id = pair[0]
                context_id = pair[1]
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

                loss_val += loss


    


    word = input("give a word to give most similar: \n")
    print(most_similar(word, wti, itw))


