"""FastAPI server for the next-word LSTM.  Run: uvicorn app:app --port 8000"""
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from common import encode, pad_left

ART = os.getenv("MODEL_DIR", "artifacts")
model = tf.keras.models.load_model(os.path.join(ART, "model.keras"))
word_index = json.load(open(os.path.join(ART, "vocab.json"), encoding="utf-8"))
SEQ_LEN = json.load(open(os.path.join(ART, "config.json")))["seq_len"]
index_word = {i: w for w, i in word_index.items()}

app = FastAPI(title="LSTM next-word generator")


class GenerateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    n_words: int = Field(10, ge=1, le=50)
    temperature: float = Field(0.0, ge=0.0, le=2.0, description="0 = always the most likely word")


def next_word(ids, temperature):
    x = np.array([pad_left(ids, SEQ_LEN)], dtype="int32")
    probs = model(x, training=False).numpy()[0].astype("float64")
    probs[0] = 0.0  # never predict the padding token
    if temperature == 0:
        return int(np.argmax(probs))
    probs = probs ** (1.0 / temperature)
    probs /= probs.sum()
    return int(np.random.choice(len(probs), p=probs))


@app.get("/health")
def health():
    return {"status": "ok", "vocab_size": len(word_index) + 1}


@app.post("/generate")
def generate(req: GenerateRequest):
    ids = encode(req.text, word_index)
    if not ids:
        raise HTTPException(422, "None of the words are in the model's vocabulary.")
    out = []
    for _ in range(req.n_words):
        w = next_word(ids, req.temperature)
        ids.append(w)
        out.append(index_word[w])
    return {"prompt": req.text, "generated": " ".join(out), "text": req.text + " " + " ".join(out)}


PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>LSTM next-word generator</title>
<body style="font:16px system-ui;max-width:640px;margin:40px auto;padding:0 16px">
<h2>LSTM next-word generator</h2>
<input id=t value="what is the fee" style="width:100%;padding:8px">
<p>Words: <input id=n type=number value=10 min=1 max=50 style="width:70px">
Temperature: <input id=k type=number value=0 min=0 max=2 step=0.1 style="width:70px">
<button onclick=go()>Generate</button></p>
<pre id=o style="white-space:pre-wrap"></pre>
<script>
async function go(){
 const r=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({text:t.value,n_words:+n.value,temperature:+k.value})});
 const d=await r.json(); o.textContent=r.ok?d.text:(d.detail||'Error');
}
</script>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
