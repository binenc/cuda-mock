# cuda-mock appliance — real NVIDIA nvcc, mock CUDA runtime, kernels executed
# on the host CPU by a Rust PTX interpreter. No GPU needed.
#
# Build from the REPO ROOT (the context includes bin/nvidia-smi):
#   docker build -f appliance/Dockerfile -t cuda-mock-appliance .
# Use:
#   docker run --rm -v "$PWD":/src -w /src cuda-mock-appliance \
#     bash -c "nvcc my_kernels.cu -o app && ./app"

# ---- stage 1: build the PTX interpreter --------------------------------------
FROM docker.io/library/rust:1-slim AS ptxbuild
COPY appliance/ptxrt /ptxrt
WORKDIR /ptxrt
RUN cargo test --release && cargo build --release

# ---- stage 2: the appliance ----------------------------------------------------
FROM docker.io/nvidia/cuda:12.4.1-devel-ubuntu22.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*

COPY appliance/stub/ /opt/cumock/src/
COPY include/cumock/blas_core.h /opt/cumock/src/blas_core.h
COPY include/cumock/rand_core.h /opt/cumock/src/rand_core.h
COPY include/cumock/fft_core.h /opt/cumock/src/fft_core.h
COPY include/cumock/sparse_core.h /opt/cumock/src/sparse_core.h
COPY --from=ptxbuild /ptxrt/target/release/libptxrt.a /opt/cumock/src/

RUN mkdir -p /opt/cumock/lib /opt/cumock/bin \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/cudart_shim.cpp /opt/cumock/src/libptxrt.a \
        -o /opt/cumock/lib/libcudart.so.12 -Wl,-soname,libcudart.so.12 \
        -Wl,--version-script=/opt/cumock/src/libcudart.ver \
        -lpthread -ldl -lm \
    && ln -s libcudart.so.12 /opt/cumock/lib/libcudart.so \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/cuda_stub.cpp /opt/cumock/src/libptxrt.a \
        -o /opt/cumock/lib/libcuda.so.1 -Wl,-soname,libcuda.so.1 \
        -lpthread -ldl -lm \
    && ln -s libcuda.so.1 /opt/cumock/lib/libcuda.so \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/cublas_shim.cpp \
        -o /opt/cumock/lib/libcublas.so.12 -Wl,-soname,libcublas.so.12 \
        -Wl,--version-script=/opt/cumock/src/libcublas.ver \
    && ln -s libcublas.so.12 /opt/cumock/lib/libcublas.so \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/curand_shim.cpp \
        -o /opt/cumock/lib/libcurand.so.10 -Wl,-soname,libcurand.so.10 \
        -Wl,--version-script=/opt/cumock/src/libcurand.ver \
    && ln -s libcurand.so.10 /opt/cumock/lib/libcurand.so \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/cufft_shim.cpp \
        -o /opt/cumock/lib/libcufft.so.11 -Wl,-soname,libcufft.so.11 \
        -Wl,--version-script=/opt/cumock/src/libcufft.ver \
    && ln -s libcufft.so.11 /opt/cumock/lib/libcufft.so \
    && g++ -shared -fPIC -O2 -std=c++17 -Wno-deprecated-declarations \
        -I/usr/local/cuda/include -I/opt/cumock/src \
        /opt/cumock/src/cusparse_shim.cpp \
        -o /opt/cumock/lib/libcusparse.so.12 -Wl,-soname,libcusparse.so.12 \
        -Wl,--version-script=/opt/cumock/src/libcusparse.ver \
    && ln -s libcusparse.so.12 /opt/cumock/lib/libcusparse.so \
    && echo /opt/cumock/lib > /etc/ld.so.conf.d/000-cumock.conf \
    && ldconfig

COPY appliance/bin/nvcc /opt/cumock/bin/nvcc
COPY bin/nvidia-smi /opt/cumock/bin/nvidia-smi
COPY appliance/tests/ /opt/cumock/tests/
RUN chmod +x /opt/cumock/bin/nvcc /opt/cumock/bin/nvidia-smi /opt/cumock/tests/run.sh

# /opt/cumock/bin first so the nvcc wrapper and nvidia-smi shim win;
# /opt/cumock/lib first so the mock libcudart.so.12 is loaded.
ENV PATH=/opt/cumock/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/cumock/lib

# Drop the NGC entrypoint: its "NVIDIA Driver was not detected" warning is
# exactly the noise this appliance exists to eliminate.
ENTRYPOINT []
CMD ["/bin/bash"]
