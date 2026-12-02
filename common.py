"""Text helpers shared by train.py and app.py (no TensorFlow needed here)."""
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def build_vocab(text):
    """word -> index. Index 0 is reserved for padding."""
    counts = Counter(tokenize(text))
    return {word: i + 1 for i, (word, _) in enumerate(counts.most_common())}


def encode(text, word_index):
    """Words -> ids. Unknown words are dropped."""
    return [word_index[w] for w in tokenize(text) if w in word_index]


def pad_left(seq, length):
    """Keep the last `length` ids and pad zeros on the left."""
    seq = seq[-length:]
    return [0] * (length - len(seq)) + seq
