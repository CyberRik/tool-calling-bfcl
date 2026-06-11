# DEPRECATED — use Dockerfile.unsloth

# ---------------------------
# ARG定義
# ---------------------------
ARG IMAGE=nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

FROM ${IMAGE}

# 基本設定
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=$CUDA_HOME
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
ENV CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH

# APT キャッシュ利用 & 開発環境インストール
RUN --mount=type=cache,target=/var/lib/apt,sharing=locked \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    sed -i 's|archive.ubuntu.com|jp.archive.ubuntu.com|g' /etc/apt/sources.list \
    && sed -i 's|http://security.ubuntu.com/ubuntu|http://jp.archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list \
    && apt-get update && apt-get install -y \
        wget \
        build-essential \
        git \
        curl \
        cmake \
        libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install triton from source for latest blackwell support
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    git clone https://github.com/triton-lang/triton.git && \
    cd triton && \
    git checkout c5d671f91d90f40900027382f98b17a3e04045f6 && \
    pip install -r python/requirements.txt && \
    pip install . && \
    cd ..

# Install xformers from source for blackwell support
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    git clone -b v0.0.33 --depth=1 https://github.com/facebookresearch/xformers --recursive && \
    cd xformers && \
    export TORCH_CUDA_ARCH_LIST="12.1" && \
    python setup.py install && \
    cd ..

ENV FLASH_ATTN_CUDA_ARCHS="121"
ENV NVCC_THREADS=2       
ENV MAX_JOBS=16         
ENV FLASH_ATTENTION_FORCE_BUILD="TRUE"

# install flash attention2
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    git clone https://github.com/Dao-AILab/flash-attention \
    && cd flash-attention \
    && git checkout v2.8.2 \
    && TORCH_CUDA_ARCH_LIST="12.1" MAX_JOBS=8 pip install . --no-build-isolation \
    && cd ..

# install unsloth and dependencies
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-deps transformers==5.2.0 trl==0.26.1 && \
    pip install --force-reinstall https://github.com/bitsandbytes-foundation/bitsandbytes/releases/download/continuous-release_main/bitsandbytes-1.33.7.preview-py3-none-manylinux_2_24_aarch64.whl && \
    pip install --no-deps unsloth unsloth_zoo && \
    pip install --no-build-isolation flash-linear-attention && \
    pip install peft hf_transfer ipywidgets widgetsnbextension "datasets==4.3.0" "torchao==0.16.0" "torchvision>=0.26.0"


# install causal-conv1d for Qwen GatedDelta and mamba_ssm
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    git clone https://github.com/Dao-AILab/causal-conv1d.git \
    && cd causal-conv1d \
    && TORCH_CUDA_ARCH_LIST="12.1" MAX_JOBS=8 pip install . --no-build-isolation \
    && cd ..

WORKDIR /workspace

# install requirements
COPY ./requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install -r requirements.txt

# nvcc 確認
RUN which nvcc && nvcc --version