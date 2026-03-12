import numpy as np
import re

VOCAB_SIZE = 40000
EMBEDDINGS = 100

def process(texts):
    # we want to process the text into separate sententces and inside separate words - [[word1, word2] , [word1, word2]]
    processed = re.findall(r"\w+", texts.lower())
    processed = sorted(set(processed))
    # Skip - gram
    # creating pairs of words with id (both left and rigth)
    word_to_id = {w:i for i, w in enumerate(processed)}
    id_to_word = {i:w for i, w in enumerate(processed)}
    # corpus are the main ids
    corpus = [word_to_id[w] for w in processed]

    return word_to_id, id_to_word, corpus

def make_pairs(corpus, window_size = 2):
    # this function creates a pairs of 2 words in a vector to the left and rigth of our main (center) word that we predict from
    pairs = []

    print(corpus)

    for i, center in enumerate(corpus):
        for j in range(-window_size, window_size+1):
            if j == 0:
                continue

            index = i + j
            if 0 <= index < len(corpus):
                context = corpus[index]
                pairs.append((center, context))

    return pairs


def read_file(name):
    # function to read the text files
    pass

def train_one_epoch(model, loader, optimizerm, criterion, x):
    total_loss = 0.0
    
    for X1, X2, y in loader:
        # 
        pass

def softmax():
    pass

sample_text = """
we are what we repeatedly do excellence then is not an act but a habit
the only true wisdom is in knowing you know nothing
to know what you know and what you do not know that is true knowledge
"""

if __name__ == "__main__":
    texts = read_file("")
    wti, itw, corpus = process(sample_text)
    V = len(corpus)
    # print(wti)
    # print(itw)
    pairs = make_pairs(corpus, 2)
    print(pairs)

    # two random matrices of weights for each one-hot word vector
    W_in = np.random.randn(V, EMBEDDINGS) * 0.01
    W_out = np.random.randn(V, EMBEDDINGS)  * 0.01

    num_epoch = 30

    # for epoch in range(num_epoch):
    #     train_one_epoch()