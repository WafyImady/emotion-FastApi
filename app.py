import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer, pipeline

app = FastAPI()

API_SECRET = os.getenv("API_SECRET", "")
MODEL_ID = "SamLowe/roberta-base-go_emotions-onnx"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = ORTModelForSequenceClassification.from_pretrained(MODEL_ID)

classifier = pipeline(
    task="text-classification",
    model=model,
    tokenizer=tokenizer,
    top_k=None,
    truncation=True,
    max_length=512
)

class TextInput(BaseModel):
    inputs: str = Field(..., min_length=1, max_length=3000)

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: TextInput, x_api_key: str = Header(default="")):
    if API_SECRET and x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return [classifier(data.inputs)[0]]
