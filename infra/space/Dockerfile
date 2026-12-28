FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src src
COPY bundle bundle
ENV PYTHONPATH=/app/src MFR_ROOT=/app MFR_BUNDLE=/app/bundle PYTHONUNBUFFERED=1 ORT_THREADS=2
# One request is a few small steps. With a thread per CPU, NumPy, LightGBM and ONNX Runtime fight over cores
ENV OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
RUN useradd --uid 1000 app
USER app
EXPOSE 8000
CMD ["uvicorn", "mfr.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
