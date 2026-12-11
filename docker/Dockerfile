# syntax=docker/dockerfile:1

FROM node:22-bookworm-slim AS web-build
WORKDIR /build
COPY packages/shared/package.json packages/shared/package-lock.json packages/shared/tsconfig.json ./packages/shared/
RUN cd packages/shared && npm ci --no-audit --no-fund
COPY packages/shared ./packages/shared
COPY apps/web/package.json apps/web/package-lock.json apps/web/tsconfig.json apps/web/vite.config.ts apps/web/index.html ./apps/web/
RUN cd apps/web && npm ci --no-audit --no-fund
COPY apps/web ./apps/web
RUN cd apps/web && npm run build

FROM python:3.12-slim AS trainer-deps
WORKDIR /install
COPY apps/trainer/pyproject.toml ./
COPY apps/trainer/neuroforge ./neuroforge
RUN pip install --no-cache-dir --prefix=/install/deps "torch==2.5.1+cpu" --index-url https://download.pytorch.org/whl/cpu \
 || pip install --no-cache-dir --prefix=/install/deps torch
RUN pip install --no-cache-dir --prefix=/install/deps .

FROM python:3.12-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NEUROFORGE_DATA_DIR=/data NEUROFORGE_JOBS_DIR=/tmp/neuroforge-jobs
COPY --from=trainer-deps /install/deps /usr/local
COPY apps/trainer/neuroforge ./neuroforge
COPY --from=web-build /build/apps/web/dist ./web
RUN mkdir -p /data /tmp/neuroforge-jobs
EXPOSE 8000
CMD ["uvicorn", "neuroforge.main:app", "--host", "0.0.0.0", "--port", "8000"]
