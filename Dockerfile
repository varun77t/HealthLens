# HealthLens: one container serving the API at /api and the built frontend at /.

# --- 1. build the frontend ---------------------------------------------------------------
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- 2. the Python service ---------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    # One worker and one BLAS thread: a small instance has little memory and one CPU.
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# OpenCV (pulled in by the OCR engine) needs these shared libraries even when headless.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt ./
RUN pip install -r requirements-deploy.txt

COPY config.py alembic.ini ./
COPY backend ./backend
COPY ml ./ml
COPY migrations ./migrations
COPY models ./models
COPY reports ./reports
COPY demo_reports ./demo_reports
COPY --from=web /web/dist ./frontend/dist

RUN useradd --create-home app && mkdir -p data && chown -R app /app
USER app

# Render supplies PORT. Migrations run on every start; they are a no-op when up to date.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn backend.serve:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
