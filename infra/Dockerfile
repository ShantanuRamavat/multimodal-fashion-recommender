FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY infra/requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY pyproject.toml .
COPY src src
ENV PYTHONPATH=/app/src MFR_ROOT=/app MFR_BUNDLE=/app/bundle PYTHONUNBUFFERED=1
# One request is a few small steps. With a thread per CPU, NumPy, LightGBM and ONNX Runtime fight over cores
ENV OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
RUN useradd --system app && mkdir -p /app/bundle && chown app /app/bundle
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/readyz', timeout=2)"
CMD ["uvicorn", "mfr.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
