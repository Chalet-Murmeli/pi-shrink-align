FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 18480

CMD ["python3", "-m", "pi_shrink_align.cli", "serve", "--host", "0.0.0.0", "--port", "18480"]
