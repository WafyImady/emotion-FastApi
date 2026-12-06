FROM python:3.10-slim

RUN useradd -m appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
RUN chown -R appuser:appuser /app

USER appuser

# Pre-download the 125MB quantized model during build so startup uses minimal RAM
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('SamLowe/roberta-base-go_emotions-onnx', 'onnx/model_quantized.onnx'); hf_hub_download('SamLowe/roberta-base-go_emotions-onnx', 'tokenizer.json')"

# Prevent Linux glibc from over-allocating memory arenas
ENV MALLOC_ARENA_MAX=2

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
