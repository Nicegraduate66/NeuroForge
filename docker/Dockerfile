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
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY apps/trainer/pyproject.toml ./pyproject.toml
COPY apps/trainer/neuroforge ./neuroforge

# Install CPU-only torch explicitly from the PyTorch CPU index. The build arg
# lets a CUDA host override it, but the default never pulls cudnn/cublas/nccl.
ARG TORCH_VERSION=2.5.1+cpu
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"

# Remaining deps. A constraints file pins torch to the CPU build so pip's
# resolver cannot upgrade it back to a CUDA wheel.
RUN printf 'torch==%s\n' "${TORCH_VERSION}" > /tmp/constraints.txt \
 && pip install --no-cache-dir -c /tmp/constraints.txt --extra-index-url "${TORCH_INDEX}" fastapi 'uvicorn[standard]' pydantic numpy \
 && pip install --no-cache-dir -c /tmp/constraints.txt --extra-index-url "${TORCH_INDEX}" .

FROM python:3.12-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NEUROFORGE_DATA_DIR=/data NEUROFORGE_JOBS_DIR=/tmp/neuroforge-jobs \
    VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:$PATH"
COPY --from=trainer-deps /opt/venv /opt/venv
COPY apps/trainer/neuroforge ./neuroforge
COPY --from=web-build /build/apps/web/dist ./web
RUN mkdir -p /data /tmp/neuroforge-jobs
EXPOSE 8000
CMD ["uvicorn", "neuroforge.main:app", "--host", "0.0.0.0", "--port", "8000"]
