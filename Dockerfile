FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    openbabel \
    libopenbabel-dev \
    wget \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set python3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Install UniDock (GPU-accelerated Vina)
# If UniDock binary is not available via pip, fall back to Vina CPU
RUN pip install vina || true

# Python dependencies
COPY pyproject.toml /app/pyproject.toml
WORKDIR /app
RUN pip install rdkit selfies meeko biopython vina torch numpy scikit-learn \
    pandas matplotlib pyyaml requests 2>/dev/null || \
    pip install rdkit-pypi selfies meeko biopython vina torch numpy scikit-learn \
    pandas matplotlib pyyaml requests

# Copy application code
COPY . /app

# Create data and results directories
RUN mkdir -p data/receptor data/fragments data/admet_models \
    results/populations results/molecules results/plots

# Prepare data (download PDB, build fragments -- no GPU needed)
RUN python src/prepare.py --skip-reference || echo "Prepare failed, will retry at runtime"

# Default: single GPU worker
ENTRYPOINT ["python"]
CMD ["scripts/run.py", "--gpus", "0"]
