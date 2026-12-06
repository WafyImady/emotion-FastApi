import os
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

app = FastAPI()

API_SECRET = os.getenv("API_SECRET", "")
MODEL_ID = "SamLowe/roberta-base-go_emotions-onnx"

# GoEmotions 28 labels in exact index order
LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

# Download only the 125MB quantized ONNX model and tokenizer.json
model_path = hf_hub_download(repo_id=MODEL_ID, filename="onnx/model_quantized.onnx")
tokenizer_path = hf_hub_download(repo_id=MODEL_ID, filename="tokenizer.json")

tokenizer = Tokenizer.from_file(tokenizer_path)
tokenizer.enable_truncation(max_length=512)

# Limit ONNX threads so it doesn't allocate extra memory arenas
sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 1
sess_options.inter_op_num_threads = 1
session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])

class TextInput(BaseModel):
    inputs: str = Field(..., min_length=1, max_length=3000)

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: TextInput, x_api_key: str = Header(default="")):
    if API_SECRET and x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    encoded = tokenizer.encode(data.inputs)
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

    logits = session.run(None, {
        "input_ids": input_ids,
        "attention_mask": attention_mask
    })[0][0]

    # Sigmoid activation (GoEmotions is multi-label) and sort highest first
    scores = 1 / (1 + np.exp(-logits))
    results = [
        {"label": LABELS[i], "score": float(scores[i])}
        for i in range(len(LABELS))
    ]
    results.sort(key=lambda x: x["score"], reverse=True)

    return [results]
