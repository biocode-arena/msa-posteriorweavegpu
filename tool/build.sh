#!/usr/bin/env bash
# Builds bin/pweave from src/.  Uses nvcc for the CUDA kernel when available;
# otherwise (or if the CUDA build fails) builds the CPU-only variant.
set -u
cd "$(dirname "$0")"
mkdir -p bin
CXX=${CXX:-g++}
ARCH=""
if grep -q avx2 /proc/cpuinfo 2>/dev/null && grep -q fma /proc/cpuinfo 2>/dev/null; then
  ARCH="-mavx2 -mfma"
fi
CXXFLAGS="-O3 -std=c++17 -pthread $ARCH"
build_gpu() {
  command -v nvcc >/dev/null 2>&1 || return 1
  local GEN="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_75,code=compute_75"
  nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets $GEN -c src/gpu.cu -o bin/gpu.o 2>bin/build_gpu.log \
    || nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets -c src/gpu.cu -o bin/gpu.o 2>>bin/build_gpu.log || return 1
  $CXX $CXXFLAGS -c src/main.cpp -o bin/main.o || return 1
  nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets bin/main.o bin/gpu.o -o bin/pweave.tmp \
      -Xlinker -Bstatic -lcudart_static -Xlinker -Bdynamic -ldl -lrt -lpthread \
      -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc 2>>bin/build_gpu.log \
    || nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets bin/main.o bin/gpu.o -o bin/pweave.tmp -lpthread 2>>bin/build_gpu.log \
    || return 1
  # smoke test: the binary must start (prints usage, exit code 2)
  ./bin/pweave.tmp >/dev/null 2>&1
  [ $? -eq 2 ] || return 1
  mv -f bin/pweave.tmp bin/pweave
  return 0
}
build_cpu() {
  $CXX $CXXFLAGS -DNO_CUDA src/main.cpp -o bin/pweave -static-libstdc++ -static-libgcc \
    || $CXX $CXXFLAGS -DNO_CUDA src/main.cpp -o bin/pweave
}
if build_gpu; then
  echo "built bin/pweave (CUDA + CPU)"
else
  echo "CUDA build unavailable; building CPU-only variant" >&2
  build_cpu || exit 1
  echo "built bin/pweave (CPU only)"
fi
rm -f bin/*.o bin/pweave.tmp
