FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer across
# code-only changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY pyproject.toml .

EXPOSE 8000

# ANTHROPIC_API_KEY is intentionally NOT set here -- pass it at `docker run`
# time (or via docker-compose.yml / an env file) if you want live Claude
# reasoning. Without it, the container runs fully offline out of the box.
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
