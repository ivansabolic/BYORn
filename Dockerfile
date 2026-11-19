# Container image for BYORn. Mirrors the uv-based environment described in the README:
# CUDA 12.4 + Python 3.11 + the exact versions pinned in pyproject.toml / uv.lock.
FROM nvcr.io/nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

# openjdk is only needed for the optional SPICE metric (Tables 2 and 3, --compute_spice true / SPICE=1).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates \
        libgl1 libglib2.0-0 \
        openjdk-8-jre-headless \
    && apt-get autoremove -y && apt-get clean -y && rm -rf /var/lib/apt/lists/*

# Pin the uv binary so container builds are reproducible.
COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /usr/local/bin/uv

WORKDIR /workspace

# Install Python deps first for layer caching. uv.lock pins every package (incl. torch 2.6.0+cu124).
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev && uv cache clean

ENV PATH=/opt/venv/bin:$PATH

# Copy the source last so the dependency layer is cached across code edits.
COPY . .

CMD ["bash"]
