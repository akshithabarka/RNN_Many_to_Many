# RNN Practical (Many to Many)

# Part-of-Speech Tagging using Simple RNN

# Dataset : pos_dataset.csv

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, TimeDistributed
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL = "many_to_many_rnn.keras"

# ------------------------------------
# Load Dataset
# ------------------------------------

df = pd.read_csv("pos_dataset.csv")

sentences = []
tags = []

for _, row in df.iterrows():
    sentences.append(row["sentence"].lower().split())
    tags.append(row["labels"].split())

# ------------------------------------
# Create Vocabulary Automatically
# ------------------------------------

words = set()
all_tags = set()

for sentence in sentences:
    words.update(sentence)

for tag in tags:
    all_tags.update(tag)

word2idx = {
    word: idx + 1
    for idx, word in enumerate(sorted(words))
}

idx2word = {
    idx: word
    for word, idx in word2idx.items()
}

tag2idx = {
    tag: idx
    for idx, tag in enumerate(sorted(all_tags))
}

tag2idx["PAD"] = len(tag2idx)

idx2tag = {
    idx: tag
    for tag, idx in tag2idx.items()
}

VOCAB_SIZE = len(word2idx) + 2
TAG_SIZE = len(tag2idx)
MAX_LEN = max(len(sentence) for sentence in sentences)

# ------------------------------------
# Train Model
# ------------------------------------

def train_model():

    st.write("Training Many-to-Many RNN...")

    X = []
    y = []

    for sentence, tag in zip(sentences, tags):

        X.append([
            word2idx[word]
            for word in sentence
        ])

        y.append([
            tag2idx[t]
            for t in tag
        ])

    X = pad_sequences(
        X,
        maxlen=MAX_LEN,
        padding="post"
    )

    y = pad_sequences(
        y,
        maxlen=MAX_LEN,
        padding="post",
        value=tag2idx["PAD"]
    )

    y = np.expand_dims(y, -1)

    model = Sequential()

    model.add(
        Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=64,
            input_length=MAX_LEN
        )
    )

    model.add(
        SimpleRNN(
            64,
            return_sequences=True
        )
    )

    model.add(
        TimeDistributed(
            Dense(
                TAG_SIZE,
                activation="softmax"
            )
        )
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    model.fit(
        X,
        y,
        epochs=300,
        batch_size=4,
        verbose=1
    )

    model.save(MODEL)

    with open("word2idx.pkl", "wb") as f:
        pickle.dump(word2idx, f)

    with open("tag2idx.pkl", "wb") as f:
        pickle.dump(tag2idx, f)

    st.success("Training Completed")

# ------------------------------------
# Prediction
# ------------------------------------

def predict_sentence(sentence):

    model = load_model(MODEL)

    words = sentence.lower().split()

    seq = [
        word2idx.get(word, 0)
        for word in words
    ]

    seq = pad_sequences(
        [seq],
        maxlen=MAX_LEN,
        padding="post"
    )

    prediction = model.predict(
        seq,
        verbose=0
    )

    prediction = np.argmax(
        prediction,
        axis=-1
    )[0]

    result = []

    for word, tag in zip(words, prediction):

        if idx2tag[tag] != "PAD":
            result.append((word, idx2tag[tag]))

    return result

# ------------------------------------
# Train Only Once
# ------------------------------------

if not os.path.exists(MODEL):
    train_model()

# ------------------------------------
# Streamlit UI
# ------------------------------------

st.title("Many-to-Many RNN")

st.write("Part-of-Speech Tagging using Simple RNN")

sentence = st.text_input(
    "Enter Sentence",
    "She likes music"
)

if st.button("Predict"):

    if sentence.strip() == "":

        st.warning("Please enter a sentence.")

    else:

        output = predict_sentence(sentence)

        st.subheader("Predicted Tags")

        for word, tag in output:
            st.write(f"{word} ➜ {tag}")