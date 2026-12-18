FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt constraints.txt ./
COPY wheelhouse/ ./wheelhouse/

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir \
    --no-index --find-links=wheelhouse \
    -r requirements.txt -c constraints.txt

FROM python:3.12-slim

ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY app.py selected_forecast.joblib ./

RUN useradd --uid 10001 --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

CMD ["gunicorn", "--no-control-socket", "--workers", "2", "--bind", "0.0.0.0:8000", "app:app"]
