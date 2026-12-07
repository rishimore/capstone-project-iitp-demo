# Serving image for the capstone API (Part E). Build and run from the repository root:
#   docker build -t zomato-capstone-api .
#   docker run -d --name zomato-api -p 8000:8000 zomato-capstone-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CAPSTONE_LLM=stub

WORKDIR /app

# Dependencies first, so this layer is cached when only the code changes.
# The extra index provides the CPU-only torch wheel (the default index would pull in the CUDA libraries).
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Code, models and the small data files the service reads (restaurants.csv for build_features, help-centre docs).
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/ models/
COPY experiments/ experiments/
COPY data/ data/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
