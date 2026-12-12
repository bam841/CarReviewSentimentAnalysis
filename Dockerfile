# ==============================================================================
# Docker for ML — GPU-Accelerated Trilingual Sentiment Analysis Environment
# Weeks 2 & 3 Reproducibility Specification (CUDA + cuDNN + PyTorch + Jupyter)
# ==============================================================================
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# Install system utilities for git and tokenization builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install course Python dependencies
COPY requirements_dl_course.txt /workspace/requirements_dl_course.txt
RUN pip install --upgrade pip && \
    pip install -r /workspace/requirements_dl_course.txt && \
    python -m ipykernel install --user --name trilingual_dl --display-name "Python (Trilingual DL GPU)"

# Copy project scripts, datasets, and notebook
COPY . /workspace

EXPOSE 8888

# Launch JupyterLab inside the GPU container
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
