FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies first (cached across code changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# OpenMP runtime required by LightGBM on slim Linux images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy package metadata and source code
COPY pyproject.toml README.md ./
COPY orb ./orb
RUN pip install --no-cache-dir --no-deps -e .

# Create non-root user and local data directory
RUN useradd --create-home orbuser \
    && mkdir -p /app/data \
    && chown -R orbuser:orbuser /app
USER orbuser

CMD ["python", "-m", "orb.scripts.check_connectivity"]