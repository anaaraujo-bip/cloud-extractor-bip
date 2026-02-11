# Dockerfile para Cloud Run com GPU NVIDIA - Modo LOCAL
# Base image com CUDA 12.1 e cuDNN 8 (mais recente e estável)
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

# Metadados
LABEL maintainer="ESG Compass Team"
LABEL description="Multi-format Document Extractor with DocStrange LOCAL GPU for GCP Cloud Run"

# Evitar prompts interativos
ENV DEBIAN_FRONTEND=noninteractive

# Instalar Python 3.11 e dependências do sistema
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    python3-pip \
    # OpenCV e libs de imagem
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    # DocStrange / OCR / PDF dependencies
    ghostscript \
    libgs-dev \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-por \
    tesseract-ocr-eng \
    # Utilities
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Configurar Python 3.11 como padrão
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Atualizar pip
RUN python3.11 -m pip install --upgrade pip setuptools wheel

# Criar diretório de trabalho
WORKDIR /app

# Copiar requirements
COPY requirements.txt .

# Instalar PyTorch PRIMEIRO (antes das outras dependências)
RUN pip3 install --no-cache-dir \
    torch==2.2.2 \
    torchvision==0.17.2 \
    --index-url https://download.pytorch.org/whl/cu121

# Instalar docling e docling-core (antes do docstrange)
RUN pip3 install --no-cache-dir \
    "docling>=2.0.0" \
    "docling-core>=2.0.0"

# Instalar dependências Python do requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Instalar PyMuPDF para marcadores de página
RUN pip3 install --no-cache-dir PyMuPDF

# Copiar código da aplicação
COPY main.py .

# Criar diretório temporário com permissões
RUN mkdir -p /tmp && chmod 777 /tmp

# Porta exposta
EXPOSE 8080

# Configurar variáveis de ambiente
ENV USE_GPU=true
ENV PORT=8080
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0

# 🔒 FORÇAR MODO OFFLINE - Bloquear todas APIs externas
ENV DOCLING_OFFLINE_MODE=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_DATASETS_OFFLINE=1
ENV FORCE_OFFLINE_MODE=1
ENV DOCSTRANGE_OFFLINE=1
ENV NO_INTERNET=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Comando para iniciar o servidor
CMD ["python3", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
