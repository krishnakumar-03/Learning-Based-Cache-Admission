FROM ubuntu:22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    git \
    g++ \
    python3-pybind11 \
    pybind11-dev \
    cmake \
    make \
    pkg-config \
    libglib2.0-dev \
    libzstd-dev \
    ninja-build

# Clone the fork
WORKDIR /app
RUN git clone https://github.com/AlexSutila/libcachesim-python /app

# Install pip packages
WORKDIR /app
RUN pip install . && cp build/*.so /app/libcachesim

COPY . /app
CMD ["python3", "demo.py"]
