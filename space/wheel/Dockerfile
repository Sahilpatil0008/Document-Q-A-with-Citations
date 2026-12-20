FROM python:3.12-bookworm
RUN pip install -q cmake ninja
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF -DLLAMA_CURL=OFF -DGGML_OPENMP=OFF"
RUN pip wheel --no-deps -w /wheels llama-cpp-python
