FROM nvidia/cuda:12.3.2-cudnn9-devel-ubuntu20.04

ENV TZ=Asia/Seoul
ENV DEBIAN_FRONTEND=noninteractive
ENV HOME="/root"
ENV PROJECT_PATH="${HOME}/Projects/gpu-dummy"

WORKDIR ${PROJECT_PATH}

# 필요한 패키지 설치
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libgl1-mesa-glx \
       libglib2.0-0 \
       wget \
       curl \
       make \
       build-essential \
       libssl-dev \
       zlib1g-dev \
       libbz2-dev \
       libreadline-dev \
       libsqlite3-dev \
       libncurses5-dev \
       xz-utils \
       tk-dev \
       libxml2-dev \
       libxmlsec1-dev \
       libffi-dev \
       liblzma-dev \
       git \
       vim \
       tmux

