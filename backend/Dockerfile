FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# CPU-only PyTorch keeps the image ~700 MB instead of several GB
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

# Use the committed model if present; otherwise train once at build time
RUN [ -f artifacts/model.pth ] && [ -f artifacts/meta.json ] || python train.py

# Run as a non-root user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Render (and most hosts) pass the port in $PORT
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
