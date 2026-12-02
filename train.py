"""Train the next-word LSTM and save everything the API needs to artifacts/."""
import argparse
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.models import Sequential

from common import build_vocab, encode, pad_left

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="faqs.txt")
parser.add_argument("--out", default="artifacts")
parser.add_argument("--epochs", type=int, default=100)
args = parser.parse_args()

text = open(args.data, encoding="utf-8").read()

# 1. Vocabulary and prefix sequences ("what is" -> "the", "what is the" -> "fee", ...)
word_index = build_vocab(text)
vocab_size = len(word_index) + 1  # +1 for padding index 0

sequences = []
for line in text.split("\n"):
    ids = encode(line, word_index)
    for i in range(1, len(ids)):
        sequences.append(ids[: i + 1])

max_len = max(len(s) for s in sequences)
seq_len = max_len - 1  # model input length
padded = np.array([pad_left(s, max_len) for s in sequences], dtype="int32")
X, y = padded[:, :-1], padded[:, -1]  # y stays as integer ids (sparse loss)

# 2. Model
model = Sequential([
    Embedding(vocab_size, 100),
    LSTM(150, return_sequences=True),  # pass the whole sequence to the next LSTM
    LSTM(150),
    Dense(vocab_size, activation="softmax"),
])
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.build(input_shape=(None, seq_len))
model.summary()

# 3. Train
model.fit(X, y, epochs=args.epochs, batch_size=32)

# 4. Save artifacts
os.makedirs(args.out, exist_ok=True)
model.save(os.path.join(args.out, "model.keras"))
with open(os.path.join(args.out, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(word_index, f)
with open(os.path.join(args.out, "config.json"), "w") as f:
    json.dump({"seq_len": seq_len, "vocab_size": vocab_size}, f)
print(f"Saved model to {args.out}/ (vocab={vocab_size}, seq_len={seq_len})")
