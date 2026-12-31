FROM python:3.12-slim

WORKDIR /app

# Copy requirements first so Docker caches installed Python layers
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY evals ./evals
COPY sample_docs ./sample_docs

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]