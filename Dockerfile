FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp1 is required by LightGBM on Linux slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY app.py ./
COPY pages ./pages
COPY scripts ./scripts

RUN pip install --no-build-isolation --no-deps .

# Mount data/, models/, and reports/ at runtime rather than baking large artifacts into image
RUN mkdir -p /app/data/raw /app/data/processed /app/models /app/reports/figures /app/reports/metrics /app/logs

EXPOSE 8501 8000

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
